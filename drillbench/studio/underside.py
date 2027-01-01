"""What a lens below the ligament sees of its underside, the sac and the band.

With the water on the sac folds away and leaves room beside it. There the lens stands,
at the edge of the bone, and looks across and a little up. `flavum_view.py` draws the
same things from above, where the ligament hides what hangs on it. Units: mm by the
robot's zero.
"""

import math

import numpy as np

from .flavum_view import AWAY_MM, FLESH, View, _raster, build

SIZE = 360
LENS_MM = np.array([-8.5, -3.5, 0.0])  # across, up, along from the row that it looks at
WIDE_DEG = 80.0  # from one side of the picture to the other
NEAR_MM = 8.0  # as far away things are as bright as AWAY_MM from above
UP = math.radians(15.0)  # so that it sees the edge of the ligament, 3 mm further on
AXES = np.array(  # of the picture: right, up, and where it looks
    [
        [0.0, 0.0, 1.0],
        [-math.sin(UP), math.cos(UP), 0.0],
        [math.cos(UP), math.sin(UP), 0.0],
    ]
)
ZOOM = SIZE / 2 / math.tan(math.radians(WIDE_DEG / 2))
BED = (-6.0, 20.0, -0.5, 20.0)  # of the sac before the lens: across, height, half along
BEHIND = np.array([0.030, 0.012, 0.009])  # where there is nothing to see


def camera(row):
    """From a point by the robot's zero to a pixel, for an outside policy.

    q = axes (p - origin), column = size / 2 + focal q_x / q_z, row = size / 2 - focal
    q_y / q_z.
    """
    return dict(
        origin_mm=(LENS_MM + [0.0, 0.0, row]).tolist(),
        axes=AXES.tolist(),
        focal_px=ZOOM,
        size_px=SIZE,
    )


class Underside(View):
    """A camera beside one patient. Each picture is 360 x 360 x 3 bytes."""

    def __init__(self, seed=0, side_mm=0.0, height_mm=0.0):
        super().__init__(seed, side_mm, height_mm)
        self.lens = LENS_MM - [side_mm, height_mm, 0.0]
        self.axes = AXES

    def __call__(self, sac, row, punch_at=None, jaws="open", veil=None):
        mesh = build(sac, punch_at, jaws)
        near, far, low, half = BED
        bed = [
            (near, low, -half),
            (far, low, -half),
            (far, low, half),
            (near, low, half),
        ]
        mesh.plates([bed], np.array([[p[::2] for p in bed]]), FLESH)
        at = np.concatenate(mesh.at)
        eye = self.lens + [0.0, sac.shape.roof, row]
        q = (at - eye) @ self.axes.T
        with np.errstate(divide="ignore", invalid="ignore"):
            flat = np.c_[
                SIZE / 2 + ZOOM * q[:, 0] / q[:, 2], SIZE / 2 - ZOOM * q[:, 1] / q[:, 2]
            ]
        corner = np.ascontiguousarray(np.c_[flat, q[:, 2]])
        data = np.ascontiguousarray(
            np.c_[at, np.concatenate(mesh.normal), np.concatenate(mesh.skin)]
        )
        face = np.ascontiguousarray(np.concatenate(mesh.face), np.int32)
        depth = np.full(SIZE * SIZE, np.inf)
        label = np.full(SIZE * SIZE, -1, np.int32)
        out = np.zeros((SIZE * SIZE, 8))
        arrays = (a.ctypes.data for a in (depth, label, out))
        args = corner.ctypes.data, data.ctypes.data, 8, face.ctypes.data, len(face)
        _raster()(SIZE, SIZE, *args, *arrays)
        hit = np.flatnonzero(label >= 0)
        kinds = np.full(SIZE * SIZE, -1)
        kinds[hit] = np.concatenate(mesh.kind)[label[hit]]
        colour = np.tile(BEHIND, (SIZE * SIZE, 1))
        light = (NEAR_MM / AWAY_MM) ** 2
        colour[hit] = light * self._shade(out[hit], kinds[hit], eye)
        if veil is not None:
            colour = self._cloud(colour, depth, *veil)
        self.places = out[:, :3].reshape(SIZE, SIZE, 3)
        self.kinds = kinds.reshape(SIZE, SIZE)
        colour = colour / (1 + 0.35 * colour)
        bytes_ = (255 * np.clip(colour, 0, 1) ** (1 / 2.2) + 0.5).astype(np.uint8)
        return bytes_.reshape(SIZE, SIZE, 3)
