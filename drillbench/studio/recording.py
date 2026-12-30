"""Read an exported observation sequence without a CT, server or physics runtime.

The reader uses only Python, NumPy and OpenCV. Frame indices may be sparse.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import struct

import cv2
import numpy as np


def require(test, name):
    if not test:
        raise ValueError("Inconsistent observation sequence: " + name)


def read(path, maximum=8 * 1024 * 1024):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    require(0 < len(raw) <= maximum, path.name)
    return raw


def _pairs(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate keys")
    return obj


def _invalid(value):
    raise ValueError(f"Non-finite value {value}")


def load(path):
    return json.loads(
        read(path).decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_invalid
    )


def _rows(path):
    return list(csv.reader(io.StringIO(read(path).decode("utf-8")), strict=True))


def _camera(info):
    axes = np.asarray(info["rotation"], dtype=np.float64)
    require(
        axes.shape == (3, 3)
        and np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-7)
        and np.linalg.det(axes) > 0,
        "camera orientation",
    )
    require(
        info["size"] == [720, 720]
        and info["center"] == [359.5, 359.5]
        and info["depth_mm_unit"] == 0.005,
        "image scale",
    )
    origin = np.asarray(info["origin_mm"], dtype=np.float64)
    require(origin.shape == (3,) and np.isfinite(origin).all(), "origin")
    require(0 < info["focal"] < 1.0e5 and 0 <= info["radial_k"] < 1, "intrinsics")
    return axes, origin


def directions(info, uv):
    """Convert (column, row) pixel centres to unnormalised camera rays."""
    xy = np.asarray(uv, dtype=np.float64) - info["center"]
    require(xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), "pixel array")
    r2 = np.sum(xy * xy, axis=1) / (info["size"][0] / 2) ** 2
    return np.column_stack(
        (
            xy * ((1.0 + info["radial_k"] * r2) / info["focal"])[:, None],
            np.ones(len(xy)),
        )
    )


def unproject(info, uv, depth_mm):
    """Map valid positive camera Z values into fixture XYZ in millimetres."""
    axes, origin = _camera(info)
    rays = directions(info, uv)
    z = np.asarray(depth_mm, dtype=np.float64)
    require(
        z.shape == (len(rays),) and np.isfinite(z).all() and (z > 0).all(),
        "axial depth",
    )
    return origin + (rays * z[:, None]) @ axes


def project(info, xyz_mm):
    """Invert the radial model using the real root of m + a m³ = 1."""
    axes, origin = _camera(info)
    q = (np.asarray(xyz_mm, dtype=np.float64) - origin) @ axes.T
    require(
        q.ndim == 2
        and q.shape[1] == 3
        and np.isfinite(q).all()
        and (q[:, 2] > 0).all(),
        "camera-space point",
    )
    xy = q[:, :2] * (info["focal"] / q[:, 2, None])
    a = info["radial_k"] * np.sum(xy * xy, axis=1) / (info["size"][0] / 2) ** 2
    m = 1.0 / np.cbrt(1.0 + a)
    for _ in range(8):
        m -= (m + a * m**3 - 1.0) / (1.0 + 3.0 * a * m**2)
    return info["center"] + xy * m[:, None], q[:, 2]


@dataclass(frozen=True, slots=True)
class Frame:
    tick: int
    info: dict
    state: dict
    rgb: np.ndarray
    depth_mm: np.ndarray
    tags: np.ndarray
    section: np.ndarray

    @property
    def valid(self):
        return self.depth_mm > 0

    def points(self, stride=1):
        """Return XYZ, pixel RGB and first-hit class for each valid pixel."""
        require(type(stride) is int and 1 <= stride <= 720, "pixel stride")
        v, u = np.nonzero(self.valid[::stride, ::stride])
        v, u = v * stride, u * stride
        xyz = unproject(self.info, np.column_stack((u, v)), self.depth_mm[v, u])
        return xyz, self.rgb[v, u], self.tags[v, u]


def pointcloud_ply(frame, stride=1):
    xyz, rgb, tags = frame.points(stride)
    header = f"""ply
format binary_little_endian 1.0
comment DrillBench Studio simulated observation at step {frame.tick}
comment XYZ in fixture mm. RGB includes optics. Label is the first mesh hit.
comment Preserve input attribution and terms in the accompanying sequence README.txt.
element vertex {len(tags)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar label
end_header
"""
    cloud = np.empty(
        len(tags), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("label", "u1")]
    )
    cloud["xyz"], cloud["rgb"], cloud["label"] = xyz, rgb, tags
    return header.encode("ascii") + cloud.tobytes()


# Guard dimensions and PNG bit depth before passing the data to the decoder.
CHANNELS = {
    "rgb": (720, 8, 2),
    "tags": (720, 8, 0),
    "depth": (720, 16, 0),
    "section": (640, 8, 2),
}


def _image(folder, channel, entry):
    raw = read(folder / channel / entry["file"], 4 * 1024 * 1024)
    require(sha256(raw).hexdigest() == entry["sha256"][channel], channel + " hash")
    side, depth, kind = CHANNELS[channel]
    require(
        raw.startswith(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
            + struct.pack(">IIBB", side, side, depth, kind)
        ),
        channel + " header",
    )
    array = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    shape = (side, side, 3) if kind else (side, side)
    require(
        array is not None
        and array.shape == shape
        and array.dtype == np.dtype(f"u{depth // 8}"),
        channel + " pixels",
    )
    return cv2.cvtColor(array, cv2.COLOR_BGR2RGB) if kind else array


class Recording:
    """Validate metadata and traces on open. Decode and verify channels lazily."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        try:
            self._open()
        except (
            OSError,
            TypeError,
            IndexError,
            OverflowError,
            KeyError,
            RecursionError,
            csv.Error,
        ) as exc:
            raise ValueError("Invalid sequence metadata") from exc

    def _open(self):
        index = load(self.folder / "index.json")
        require(
            index["format"] == "drillbench.observations/1"
            and index["decision_hz"] == 10,
            "format",
        )
        self.document = doc = load(self.folder / "project.json")
        self.report = report = load(self.folder / "report.json")
        require(
            set(doc) == {"project", "index", "tick", "compare"}
            and all(doc[k] == report[k] for k in doc),
            "project",
        )
        p = doc["project"]
        slot = doc["index"]
        require(type(slot) is int and 0 <= slot < len(p["paths"]), "selected path")
        require(
            p["case"] == index["case"] and p["engine"] == index["engine"], "fixture"
        )
        self.trace = trace = report["traces"][slot]
        self.digest = sha256(
            json.dumps(
                trace, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        require(
            len(trace) == 106
            and self.digest == p["paths"][slot]["digest"] == index["digest"],
            "trajectory digest",
        )
        commands = _rows(self.folder / "commands.csv")
        require(
            commands
            == [["step", "request"]]
            + [[str(i), r["request"]] for i, r in enumerate(trace[1:], 1)],
            "command alignment",
        )
        fields = list(trace[0])
        require(
            _rows(self.folder / "trace.csv")
            == [fields]
            + [
                [str(row[k]) if row[k] is not None else "" for k in fields]
                for row in trace
            ],
            "trace alignment",
        )
        self._frames = index["frames"]
        require(
            isinstance(self._frames, list) and 1 <= len(self._frames) <= 106,
            "frame count",
        )
        self.ticks = tuple(item["tick"] for item in self._frames)
        require(
            all(type(t) is int and 0 <= t <= 105 for t in self.ticks)
            and list(self.ticks) == sorted(set(self.ticks)),
            "unique ordered steps",
        )
        self._by_tick = {t: i for i, t in enumerate(self.ticks)}
        for item in self._frames:
            step = item["tick"]
            row = trace[step]
            info = item["info"]
            require(
                item["file"] == f"{step:04d}.png"
                and set(item["sha256"]) == CHANNELS.keys(),
                "channel inventory",
            )
            require(
                row["step"] == info["step"] == step
                and info["time"] == row["time"]
                and abs(info["time"] - step / 10) < 1.0e-9,
                "time",
            )
            require(
                info["case"] == p["case"]
                and info["tool"] == row["tool"]
                and info["tip_mm"] == [row[k] for k in "xyz"],
                "instrument pose",
            )
            require(
                info["fixture_to_ras"] == report["fixture_to_ras"], "frame of reference"
            )
            _camera(info)

    def __len__(self):
        return len(self.ticks)

    def at(self, tick):
        return self[self._by_tick[tick]]

    def __getitem__(self, index):
        item = self._frames[index]
        tick = item["tick"]
        images = {name: _image(self.folder, name, item) for name in CHANNELS}
        z, tags = images["depth"], images["tags"]
        require(
            np.array_equal(z == 0, tags == 0) and np.all(z <= 28000),
            "depth and label support",
        )
        require(
            np.isin(tags, [0, 22, 23, 24, 25, 50, 53, 63, 71, 91, 92]).all(),
            "unknown surface class",
        )
        return Frame(
            tick,
            item["info"],
            self.trace[tick],
            images["rgb"],
            z.astype("f") * np.float32(0.005),
            tags,
            images["section"],
        )
