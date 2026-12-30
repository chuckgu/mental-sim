"""Read-only thermal records of accepted milling steps on the synthetic lamina."""

from dataclasses import asdict, dataclass
import hashlib
import math
import json
import numpy as np

from .cut import SECOND
from .fluted import SPACED
from .lamina import Experiment, Lamina
from .servo import Drive
from .sweep import Sweep, path, Script

LEVELS = (2.0, 1.0, 0.5)


def drill(burr):
    return Experiment(
        lamina=Lamina(net=0), burr=burr, fluted_law=SPACED if burr == "fluted" else None
    )


def local_work(patch, dx, contact):
    """Undo only the sum in servo.Patch.commit. Units are joules."""
    radius = np.linalg.norm(np.cross(patch.axis, contact.delta), axis=1)
    arm = np.maximum(radius, patch.grid.h / math.sqrt(6.0))
    spindle = arm * contact.ft * (patch.omega * patch.dt)
    feed = contact.traction @ dx
    return 1.0e-3 * (spindle - feed)


class WorkMeter(Drive):
    """Keep the accepted contact. Nothing is emitted from trial positions."""

    @classmethod
    def attach(cls, world):
        d = world.drive
        if world.grid.index or d.last is not None:
            raise ValueError("Instrument an unused sweep")
        world.drive = cls(
            world.grid, d.tip, axis=d.axis, support=d.support, robot=d.robot
        )
        return world.drive

    def _solve(self, *args, **kwargs):
        result = super()._solve(*args, **kwargs)
        self.contact = result[:3]
        return result

    def cells(self, cut):
        if self.last.cut is not cut:
            raise ValueError("Only the last accepted sample is available")
        patch, dx, c = self.contact
        if c is None or not c.take.any():
            if cut.heat_j or cut.removed_mm3:
                raise ArithmeticError("Missing cutting sites")
            return np.empty(0, int), np.empty(0), np.empty(0)
        work = local_work(patch, dx, c)
        active = c.take > 0
        supplied = cut.drive_j + cut.feed_j
        if np.any(work < -1.0e-14) or not math.isclose(
            work[active].sum(), supplied, abs_tol=1.0e-13, rel_tol=1.0e-12
        ):
            raise ArithmeticError("Contact work does not match the accepted cut")
        power = np.maximum(0.0, work[active])
        if cut.heat_j and not power.sum():
            raise ArithmeticError("Heat without positive work")
        heat = (
            power * (cut.heat_j / power.sum()) if cut.heat_j else np.zeros_like(power)
        )
        return np.ravel_multi_index(c.ix, self.grid.shape)[active], c.take[active], heat


@dataclass(frozen=True)
class Crossing:
    target_mm: float
    actual_mm: float
    index: int
    fraction: float
    time_s: float
    heat_j: float
    jump: bool


@dataclass(frozen=True)
class Tape:
    """Compact xyz voxel stream. Each interval owns offsets[i]:offsets[i+1]."""

    summary: dict
    stops: tuple
    layers: np.ndarray
    dt: np.ndarray
    offsets: np.ndarray
    cells: np.ndarray
    left: np.ndarray
    heat: np.ndarray

    def arrays(self):
        return {
            k: getattr(self, k)
            for k in ("layers", "dt", "offsets", "cells", "left", "heat")
        }

    def digest(self):
        d = hashlib.sha256()
        for a in self.arrays().values():
            d.update(str((a.shape, a.dtype.str)).encode())
            d.update(a.tobytes())
        return d.hexdigest()

    def verify(self):
        if not (
            self.layers.ndim == 3
            and len(self.dt) > 0
            and self.offsets.shape == (len(self.dt) + 1,)
            and self.offsets[0] == 0
            and self.offsets[-1] == len(self.cells)
            and self.cells.shape
            == self.heat.shape
            == self.left.shape
            == (len(self.cells),)
            and np.all(np.diff(self.offsets) >= 0)
            and np.all((self.cells >= 0) & (self.cells < self.layers.size))
            and np.all((self.left >= 0) & (self.left <= 1))
            and np.all((self.heat >= 0) & np.isfinite(self.heat))
            and np.all((self.dt > 0) & np.isfinite(self.dt))
        ):
            raise ValueError("Invalid thermal contact tape")

    def save(self, path):
        self.verify()
        meta = dict(
            summary=self.summary,
            stops=[asdict(a) for a in self.stops],
            digest=self.digest(),
        )
        with open(path, "wb") as f:
            np.savez_compressed(
                f, meta=json.dumps(meta, allow_nan=False), **self.arrays()
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            info = json.loads(str(a["meta"]))
            t = cls(
                info["summary"],
                tuple(Crossing(**v) for v in info["stops"]),
                **{k: a[k] for k in a if k != "meta"},
            )
        t.verify()
        if t.digest() != info["digest"]:
            raise ValueError("Changed contact tape")
        return t


class Passage:
    def __init__(self, shape, h, levels=LEVELS):
        self.shape, self.h, self.levels = shape, h, levels
        self.remain = np.ones(math.prod(shape))
        self.height = np.full(shape[0] * shape[1], h * shape[2])
        self.stops = []
        self.dt = []
        self.offsets = [0]
        self.steps = []
        self.time_s = self.heat_j = 0.0

    def add(self, dt, ix, take, energy, *, broken=False):
        if not (
            0.0 < dt < math.inf
            and ix.shape == take.shape == energy.shape
            and ix.ndim == 1
            and np.all((ix >= 0) & (ix < len(self.remain)))
            and np.all((energy >= 0) & np.isfinite(energy))
            and np.all((take > 0) & (take <= self.remain[ix] + 1.0e-12))
        ):
            raise ValueError("Invalid moving cut")
        left = np.maximum(0.0, self.remain[ix] - take)
        joules = float(energy.sum())
        if len(ix):
            # Several cut cells may be in one vertical column.
            col, rev = np.unique(ix // self.shape[-1], return_inverse=True)
            loss = np.bincount(rev, take) * self.h
            initial = self.height[col]
            final = initial - loss
            while (
                len(self.stops) < len(self.levels)
                and final.min() <= self.levels[len(self.stops)]
            ):
                target = self.levels[len(self.stops)]
                part = 1.0 if broken else float(((initial - target) / loss).min())
                self.stops.append(
                    Crossing(
                        target,
                        float((initial - part * loss).min()),
                        len(self.dt),
                        part,
                        self.time_s + part * dt,
                        self.heat_j + part * joules,
                        broken,
                    )
                )
            self.height[col] = final
        self.time_s += dt
        self.heat_j += joules
        self.remain[ix] = left
        self.steps.append((ix.astype(np.int32), left, energy))
        self.dt.append(dt)
        self.offsets.append(self.offsets[-1] + len(ix))

    def finish(self, layers, summary):
        record = Tape(
            summary,
            tuple(self.stops),
            np.ascontiguousarray(layers, np.uint8),
            np.array(self.dt, float),
            np.array(self.offsets, np.int64),
            *(np.concatenate(a) for a in zip(*self.steps, strict=True)),
        )
        record.verify()
        return record


def cut_tape(burr, n, ms):
    """Run the two-version controller once. The temperature branches share its clock."""
    if n not in (3, 6) or ms not in (1, 2):
        raise ValueError("Use the two study pitches and controller intervals")
    case = drill(burr)
    world = Sweep(case, h=1 / n, dt=ms * 0.001)
    m = WorkMeter.attach(world)
    g = world.grid
    region = tuple(slice(int(s.min()), int(s.max()) + 1) for s in np.nonzero(g.solid))
    layer = g.layers[region]
    if not g.solid[region].all():
        raise ValueError("Requires a solid box before cutting")
    mapping = np.full(g.shape, -1, dtype=int)
    mapping[region] = np.arange(layer.size).reshape(layer.shape)
    passage = Passage(layer.shape, g.h)
    script = Script(path(case))
    drag = crush = 0.0
    energy_diff = volume_diff = 0.0
    powers = []
    for action, _, _ in script(world):
        for row in world.intervals(action):
            s = row.sample
            cut = s.cut
            drag += s.drag_heat_j
            crush += s.crush_j
            if s.crush_j != 0.0:
                raise ArithmeticError("Volume collapse is not a chip")
            ids, take, heat = m.cells(cut)
            ix = mapping.ravel()[ids]
            if row.fracture:
                # Detached plate cells carry the temperature they had.
                # Only cells actually cut by an edge receive its work.
                changes = g.wear[region].ravel() - (1.0 - passage.remain)
                full = np.zeros_like(changes)
                full[ix] = heat
                ix = np.union1d(ix, np.flatnonzero(changes > 1.0e-13))
                take, heat = changes[ix], full[ix]
                if (take <= 0).any():
                    raise ArithmeticError("Unresolved plate event")
            passage.add(cut.dt_s, ix, take, heat, broken=row.fracture)
            energy_diff = max(energy_diff, abs(float(heat.sum()) - cut.heat_j))
            volume_diff = max(
                volume_diff, abs(float(take.sum()) * g.h**3 - cut.removed_mm3)
            )
            if cut.removed_mm3:
                powers.append(cut.heat_j / cut.dt_s)

    if not script.complete or len(passage.stops) != len(LEVELS):
        raise ArithmeticError("Incomplete milling path or depth not reached")
    error = float(abs(passage.remain - (1.0 - g.wear[region].ravel())).max())
    if max(error, energy_diff, volume_diff) > 1.0e-10 or not math.isclose(
        g.heat_j, passage.heat_j, abs_tol=1.0e-10, rel_tol=1.0e-12
    ):
        raise ArithmeticError("Cell transfer disagrees with mechanical solver")
    summary = dict(
        engine=SECOND[0],
        task=SECOND[1],
        burr=burr,
        n=n,
        controller_ms=ms,
        experiment=asdict(case),
        grid=layer.shape,
        steps=g.index,
        duration_s=g.elapsed,
        active_steps=len(powers),
        removed_mm3=g.total_mm3,
        min_remaining_mm=float(passage.height.min()),
        heat_j=g.heat_j,
        friction_drag_j=drag,
        crush_j=crush,
        feed_j=g.feed_j,
        rotation_j=g.drive_j,
        fracture_j=g.fracture_j,
        kinetic_j=g.kinetic_j,
        plates=len(g.breaks),
        wt_error=error,
        volume_residual_mm3=volume_diff,
        heat_residual_j=energy_diff,
        active_heat_w_p05_p50_p95=np.quantile(powers, [0.05, 0.5, 0.95]).tolist(),
    )
    return passage.finish(layer, summary)
