"""Line of sight from an opened inner face to an offset scope after retraction.

The recorder is read-only. Optical results never change the pass controller.
Only derived measurements leave the local directory.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from drillbench.studio.lamina import TOP, RADIUS
from drillbench.studio.laminar_window import TRAVEL_MM

ANGLES = tuple(range(0, 41, 5))
SIDES = {"-y": (0, -1), "+y": (0, 1), "-x": (-1, 0), "+x": (1, 0)}
DISTANCE = 24.0
STEP = 0.08
TRACE_MM = 22.0
CLEARANCE = 0.02
CUTS = (0.2, 1.0)


@lru_cache(maxsize=1)
def stamp():
    return sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Frame:
    axes: tuple
    h: float
    solid: np.ndarray
    columns: np.ndarray
    opened: np.ndarray
    margin_mm: float
    time_s: float

    @classmethod
    def read(cls, g, margin, t):
        cols = g.initial_mm > 0
        return cls(
            tuple(a - b for a, b in zip(g.axes, TOP)),
            float(g.h),
            g.field > 0.5,
            cols,
            cols & (g.remaining_mm < 1.0e-8),
            float(margin),
            float(t),
        )

    def arrays(self):
        x, y, z = self.axes
        return dict(
            x=x,
            y=y,
            z=z,
            solid=self.solid,
            columns=self.columns,
            opened=self.opened,
            params=np.asarray([self.h, self.margin_mm, self.time_s], dtype="<f8"),
        )

    def digest(self):
        digest = sha256()
        for name, a in self.arrays().items():
            digest.update(name.encode())
            digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
            digest.update(a.tobytes())
        return digest.hexdigest()


class Capture:
    """Keep a single grid, even when the last permitted pass is still closed."""

    def __init__(self):
        self.frame = None

    def record(self, g, margin, t):
        if self.frame is None or not self.frame.opened.any():
            self.frame = Frame.read(g, margin, t)

    def save(self, path):
        if self.frame is None:
            raise ValueError("No survey of the cut")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **self.frame.arrays())
        tmp.replace(path)
        return self.frame.digest()


def load(path, digest):
    with np.load(path, allow_pickle=False) as a:
        h, margin, t = map(float, a["params"])
        frame = Frame(
            (a["x"], a["y"], a["z"]),
            h,
            a["solid"],
            a["columns"],
            a["opened"],
            margin,
            t,
        )
    if frame.digest() != digest:
        raise ValueError("First opening grid has changed")
    return frame


def verify(frame, row, trace):
    """Reject a later opening, a grid from another cut or a mismatched clock."""
    index = int(np.argmin(np.abs(trace[:, 3] - frame.time_s)))
    area = frame.opened.sum() * frame.h**2
    if (
        abs(trace[index, 3] - frame.time_s) > 1e-7
        or abs(trace[index, 4] - area) > 1.0e-8
    ):
        raise ValueError("Grid and recorded opening do not agree")
    if row["first_s"] is not None:
        for reading in row["readings"]:
            if reading["end_s"] >= row["first_s"] - 1.0e-9:
                if abs(reading["end_s"] - frame.time_s) > 1.0e-7:
                    raise ValueError("Not the first open traverse")
                break


def _rays(frame, outer, origins, side, angle):
    # Positions are measured from the nominal entry, in spindle coordinates.
    theta = np.radians(angle)
    lens = DISTANCE * np.array([*(np.sin(theta) * np.asarray(side)), np.cos(theta)])
    d = lens - origins
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = (
        origins[:, None, :]
        + np.arange(0.0, TRACE_MM, STEP)[None, :, None] * d[:, None, :]
    )
    lo = np.array([a[0] for a in frame.axes])
    ix = np.floor((p - lo) / frame.h + 0.5).astype(np.int64)
    domain = np.all((ix >= 0) & (ix < frame.solid.shape), axis=-1)
    # Outside the cropped grid or away from the sampled sheet, extend the
    # planned outer surface. Do not treat the artificial crop as a portal.
    blocked = p[:, :, 2] < outer[0] * p[:, :, 0] + outer[1] * p[:, :, 1]
    i, j, k = ix[domain].T
    blocked[domain] = np.where(
        frame.columns[i, j], frame.solid[i, j, k], blocked[domain]
    )
    clear = np.count_nonzero(~blocked.any(axis=1))
    # Count the union. A wall cell shared by several rays is removed only once.
    cells = ix[blocked]
    if not cells.size:
        return clear, 0, 0.0
    unique = len(np.unique(cells, axis=0))
    axis = 1 if side[1] else 0
    end = RADIUS + (TRAVEL_MM / 2 if axis else 0.0)
    extension = float(np.max(p[:, :, axis][blocked] * side[axis]) - end)
    return clear, unique, max(0.0, extension)


def measure(frame, sample):
    """Count axial column areas, not projected image pixels."""
    i, j = np.nonzero(frame.opened)
    x, y = frame.axes[0][i], frame.axes[1][j]
    _, inner = sample.heights(x, y)
    source = np.column_stack((x, y, inner + CLEARANCE))
    seen, extra, vol = {}, {}, {}
    for name, side in SIDES.items():
        for tilt in ANGLES:
            k = f"{name}{tilt}"
            n, m, d = _rays(frame, sample.slopes[0], source, side, tilt)
            seen[k] = n * frame.h**2
            extra[k] = d
            vol[k] = m * frame.h**3
    return dict(
        open_mm2=len(i) * frame.h**2,
        time_s=frame.time_s,
        margin_mm=frame.margin_mm,
        seen=seen,
        extra_mm=extra,
        extra_mm3=vol,
        grid=frame.digest(),
    )


def summary(views):
    """Both directions, all angles, and the 30-degree access cost."""
    if not views:
        return dict(n=0)

    def counts(areas):
        return [sum(a + 1e-9 >= x for a in areas) for x in CUTS]

    def extent(items):
        return [float(np.median(items)), max(items)] if items else None

    opened = [v for v in views if v["open_mm2"] > 0]

    def obstruction(key, sides):
        return extent([min(v[key][s + "30"] for s in sides) for v in opened])

    by_angle = {}
    medians = {}
    for key in views[0]["seen"]:
        a = [v["seen"][key] for v in views]
        by_angle[key] = counts(a)
        medians[key] = float(np.median(a))
    return dict(
        n=len(views),
        opened=len(opened),
        cuts_mm2=list(CUTS),
        median_open_mm2=float(np.median([v["open_mm2"] for v in views])),
        counts=by_angle,
        medians_mm2=medians,
        through20={
            s: counts(
                [min(v["seen"][s + str(a)] for a in ANGLES if a <= 20) for v in views]
            )
            for s in SIDES
        },
        extra30={
            label: dict(
                mm=obstruction("extra_mm", sides), mm3=obstruction("extra_mm3", sides)
            )
            for label, sides in (
                ("-y", ("-y",)),
                ("+y", ("+y",)),
                ("min_either", ("-y", "+y")),
            )
        },
    )
