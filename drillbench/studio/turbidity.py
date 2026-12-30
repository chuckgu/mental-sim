"""Optical depth from suspended packet volumes in the fixed Warp camera.

An optical control for this fixture, independent of rendered contrast, video
statistics and the policies. State length is measured along the actual ray.
"""

import numpy as np

from ..engine import wp
from ..scope.optics import CAM, FOCAL, SIZE, K
from .cloud import SUSPENDED, MINERAL
from .current import FREE, STOCK
from .lamina import TOP
from .particles import _cell

WIDTH = 144
Y, X = np.ogrid[:WIDTH, :WIDTH]
ROI = ((X + 0.5 - WIDTH * 0.5) ** 2 + (Y + 0.5 - WIDTH * 0.5) ** 2) < (
    0.70 * WIDTH * 0.5
) ** 2
SCALE = 1.0e9  # integer accumulation of projected area to 1e-9 mm²
QEXT = (2.0, 2.0)  # unmeasured for both components


@wp.kernel
def _collect(
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    signed_area: wp.array(dtype=wp.int64),
    origin: wp.vec3,
    h: float,
    dust: wp.array3d(dtype=wp.int64),
    fat: wp.array3d(dtype=wp.int64),
):
    i = wp.tid()
    if status[i] == SUSPENDED:
        c = _cell(position[i], origin, h)
        a = signed_area[i]
        if a > wp.int64(0):
            wp.atomic_add(dust, c[0], c[1], c[2], a)
        else:
            wp.atomic_add(fat, c[0], c[1], c[2], -a)


@wp.kernel
def _integrate(
    origin: wp.vec3,
    h: float,
    eye: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    kind: wp.array3d(dtype=int),
    dust: wp.array3d(dtype=wp.int64),
    fat: wp.array3d(dtype=wp.int64),
    width: int,
    focal: float,
    warp_k: float,
    result: wp.array2d(dtype=wp.vec2),
    ledge: wp.array2d(dtype=float),
):
    y, x = wp.tid()
    xx = float(x) + 0.5 - float(width) * 0.5
    yy = float(y) + 0.5 - float(width) * 0.5
    radius = 4.0 * (xx * xx + yy * yy) / float(width * width)
    total = wp.vec2(0.0)
    depth = float(-1.0)
    if radius < 1.0:
        direction = wp.normalize(
            front + (right * xx + down * yy) * ((1.0 + warp_k * radius) / focal)
        )
        # Enter the room. Clip to its interior and visit voxel faces in order.
        start = float(0.0)
        for a in range(3):
            u = direction[a]
            if wp.abs(u) > 1.0e-7:
                first = (origin[a] - eye[a]) / u
                last = (-origin[a] - eye[a]) / u
                start = wp.max(start, wp.min(first, last))
        c = _cell(eye + direction * (start + 0.00001), origin, h)
        axes = wp.vec3i(0)
        boundary = wp.vec3(1.0e8)
        delta = wp.vec3(1.0e8)
        for a in range(3):
            u = direction[a]
            if wp.abs(u) > 1.0e-7:
                axes[a] = wp.where(u > 0.0, 1, -1)
                wall = origin[a] + h * float(c[a] - wp.where(u > 0.0, 0, 1))
                boundary[a] = (wall - eye[a]) / u
                delta[a] = h / wp.abs(u)
        # At least one coordinate is monotone. At most Nx + Ny + Nz faces.
        limit = kind.shape[0] + kind.shape[1] + kind.shape[2]
        entered = int(-1)
        for _ in range(limit):
            i = c[0]
            j = c[1]
            k = c[2]
            if (
                i <= 0
                or j <= 0
                or k <= 0
                or i >= kind.shape[0] - 1
                or j >= kind.shape[1] - 1
                or k >= kind.shape[2] - 1
            ):
                break
            if kind[i, j, k] != FREE:
                # Positive-down depth of the first upward stock face, in mm.
                if kind[i, j, k] == STOCK and entered == 2 and axes[2] == -1:
                    depth = -(origin[2] + h * float(k))
                break
            axis = wp.where(boundary[1] < boundary[0], 1, 0)
            if boundary[2] < boundary[axis]:
                axis = 2
            stop = boundary[axis]
            total += wp.vec2(float(dust[i, j, k]), float(fat[i, j, k])) * wp.max(
                stop - start, 0.0
            )
            start = stop
            entered = axis
            c[axis] += axes[axis]
            boundary[axis] += delta[axis]
    result[y, x] = total / (SCALE * h * h * h)
    ledge[y, x] = depth


class Meter:
    """Two non-negative optical depths for each endoscope ray."""

    def __init__(self, cloud):
        self.cloud = cloud
        b = cloud.water.box
        dev = cloud.device
        self.bins = [wp.zeros(b.shape, dtype=wp.int64, device=dev) for _ in range(2)]
        src = cloud.source
        sigma = (
            np.where(src.phase == MINERAL, QEXT[0], -QEXT[1])
            * 1.5
            * src.volume_mm3
            / src.diameter_mm
        )
        if np.abs(sigma).sum() * SCALE > 2.0**62:
            raise ValueError("Optical accumulator would overflow")
        self.area = wp.array(
            np.rint(sigma * SCALE).astype(np.int64), dtype=wp.int64, device=dev
        )
        self.tau = wp.zeros((WIDTH, WIDTH), dtype=wp.vec2, device=dev)
        self.ledge = wp.zeros((WIDTH, WIDTH), dtype=float, device=dev)
        self.reference = None

    def observe(self):
        p = self.cloud
        water = p.water
        for field in self.bins:
            field.zero_()
        if p.end:
            self._collect()
        self._cast(water.kind, self.tau, self.ledge)
        return self.tau.numpy().copy()

    def _collect(self):
        p = self.cloud
        water = p.water
        wp.launch(
            _collect,
            p.end,
            inputs=[
                p.position,
                p.status,
                self.area,
                water.origin,
                water.box.pitch,
                *self.bins,
            ],
            device=p.device,
            record_tape=False,
        )

    def _cast(self, kind, tau, ledge, *, fields=None):
        p = self.cloud
        water = p.water
        wp.launch(
            _integrate,
            (WIDTH, WIDTH),
            inputs=[
                water.origin,
                water.box.pitch,
                wp.vec3(*(CAM.origin - TOP)),
                *(wp.vec3(*a) for a in CAM.axes),
                kind,
                *(self.bins if fields is None else fields),
                WIDTH,
                FOCAL * WIDTH / SIZE,
                K,
                tau,
                ledge,
            ],
            device=p.device,
            record_tape=False,
        )

    def floor(self, tau, depth):
        """Visibility of the preselected deep ledges, with occlusion scored zero."""
        current = self.ledge.numpy().copy()
        if self.reference is None:
            # The stock field contains neither instruments nor the suction bore.
            # Freeze the eligible pixels at shutoff. Never expand the mask for
            # a favourable view, and exclude uncut top, sidewalls and open holes.
            reference = wp.empty_like(self.ledge)
            self._cast(self.cloud.water.solid, wp.empty_like(self.tau), reference)
            self.reference = reference.numpy().copy()
        return floor_view(self.reference, current, tau, depth)


def floor_view(reference, current, tau, depth):
    eligible = ROI & (reference >= depth - 1.0e-5)
    count = int(eligible.sum())
    if not count:
        return 0, None, None
    visible = eligible & (abs(current - reference) <= 1.0e-5)
    transmission = np.exp(-tau[visible].sum(axis=1)).sum(dtype=np.float64)
    return count, int(visible.sum()) / count, float(transmission / count)


def clarity(tau):
    return float(np.mean(np.exp(-tau.sum(axis=2)[ROI]), dtype=np.float64))
