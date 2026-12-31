"""Saline from the sheath of the endoscope.

A biportal endoscope looks through a rod lens inside a slightly wider tube. The
saline runs in the ring between them and leaves around the lens, along the line
of sight. The chamber begins 14.5 mm ahead of the lens, so the jet is taken up
where its axis crosses the roof. Flow and momentum of the ring are kept. Mixing
with slower water on the way there is left out.

`JetFlow` adds passes to `PressureFlow` and changes none of its kernels, so
trials with the older inlet still come out bit for bit.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import label, mean
from warp.optim.linear import LinearOperator, cg

from ..engine import wp
from ..scope.optics import CAM
from .current import Chamber, FREE
from .lamina import TOP
from .momentum import _at_point
from .pressure_flow import PressureFlow

LENS_MM = 4.0  # outer diameter of the rod lens
SHEATH_MM = 5.3  # inner diameter of a 6 mm sheath, wall assumed
LAYERS = 8  # below the roof, more than water can cross in one step


@dataclass(frozen=True)
class Jet:
    centre_mm: tuple  # x and y where the axis crosses the roof
    aim: tuple  # unit vector along the axis, downward
    radius_mm: float  # across the axis

    def __post_init__(self):
        *side, down = self.aim
        if not (
            abs(math.hypot(*self.aim) - 1.0) < 1.0e-6
            and down < -0.5
            and self.radius_mm >= 0.6
        ):
            raise ValueError("The jet must point down and span a few cells")
        # A round core that meets the roof at an angle opens an ellipse.
        wide = [self.radius_mm * math.hypot(1.0, a / down) for a in side]
        if max(abs(c) + w for c, w in zip(self.centre_mm, wide)) > -Chamber().lower[0]:
            raise ValueError("The jet must enter through the roof")


def from_lens(camera=CAM, *, lens_mm=LENS_MM, sheath_mm=SHEATH_MM):
    """One round core with the open area of the ring, on the camera's axis."""
    if not 0.0 < lens_mm < sheath_mm:
        raise ValueError("The lens must fit in its sheath")
    start = camera.origin - TOP
    aim = camera.axes[2]
    x, y, _ = start - (Chamber().lower[2] + start[2]) / aim[2] * aim
    return Jet(
        (float(x), float(y)),
        tuple(map(float, aim)),
        0.5 * math.sqrt(sheath_mm**2 - lens_mm**2),
    )


@wp.kernel
def _close(section: wp.array3d(dtype=int), counts: wp.array(dtype=int)):
    j, k = wp.tid()
    if section[0, j, k] == 1:
        section[0, j, k] = 0
        wp.atomic_sub(counts, 0, 1)


@wp.kernel
def _open(
    kind: wp.array3d(dtype=int),
    origin: wp.vec3,
    h: float,
    jet: wp.vec3,
    aim: wp.vec3,
    mask: wp.array2d(dtype=int),
    counts: wp.array(dtype=int),
):
    i, j = wp.tid()
    # The roof cuts the round core at an angle.
    r = wp.vec3(
        origin[0] + (float(i) - 0.5) * h - jet[0],
        origin[1] + (float(j) - 0.5) * h - jet[1],
        0.0,
    )
    inside = wp.length(r - wp.dot(r, aim) * aim) <= jet[2]
    mask[i, j] = int(inside and kind[i, j, kind.shape[2] - 2] == FREE)
    wp.atomic_add(counts, 0, mask[i, j])


@wp.kernel
def _label(
    mask: wp.array2d(dtype=int),
    ports: wp.array3d(dtype=wp.vec3i),
    counts: wp.array(dtype=int),
):
    i, j = wp.tid()
    if mask[i, j] == 1:
        k = ports.shape[2] - 2
        code = ports[i, j, k]
        code[2] = 1
        ports[i, j, k] = code
        wp.atomic_add(counts, 1, 1)


@wp.kernel
def _fresh(
    mask: wp.array2d(dtype=int), row: int, plane: int, parent: wp.array(dtype=int)
):
    i, j = wp.tid()
    if mask[i, j] == 1:
        parent[i * plane + j * row + row - 2] = 0


@wp.func
def _back(
    kind: wp.array3d(dtype=int),
    mask: wp.array2d(dtype=int),
    start: wp.vec3,
    walk: wp.vec3,
):
    """Did this water come through the jet (1), a wall (-1), or neither (0)?"""
    roof = float(kind.shape[2]) - 1.5
    n = int(wp.ceil(2.0 * wp.max(wp.abs(walk))))
    for m in range(1, n + 1):
        p = start + walk * (float(m) / float(n))
        if p[2] >= roof:
            x = start + walk * ((roof - start[2]) / walk[2])
            return 2 * mask[int(x[0] + 0.5), int(x[1] + 0.5)] - 1
        if kind[int(p[0] + 0.5), int(p[1] + 0.5), int(p[2] + 0.5)] != FREE:
            return -1
    return 0


@wp.kernel
def _arrive(
    kind: wp.array3d(dtype=int),
    mask: wp.array2d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    centre: wp.array3d(dtype=wp.vec3),
    rates: wp.array(dtype=float),
    aim: wp.vec3,
    travel: float,
    drift: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    k += kind.shape[2] - 1 - LAYERS
    if kind[i, j, k] != FREE:
        return
    speed = face[i, j, k]
    v = drift[i, j, k]
    for a in range(3):
        q = wp.vec3i(i, j, k)
        q[a] += 1
        if kind[q[0], q[1], q[2]] == FREE:
            # The same midpoint path as in reflection.py.
            p = wp.vec3(float(i), float(j), float(k))
            p[a] += 0.5
            u = 0.5 * (centre[i, j, k] + centre[q[0], q[1], q[2]])
            u[a] = speed[a]
            half = (-0.5 * travel) * u
            origin = _back(kind, mask, p, half)
            if origin == 0:
                origin = _back(kind, mask, p, -travel * _at_point(face, p + half))
            if origin == 1:
                v[a] = rates[1] * aim[a] / aim[2]
    drift[i, j, k] = v


@wp.kernel
def _set(
    mask: wp.array2d(dtype=int),
    rates: wp.array(dtype=float),
    scale: float,
    field: wp.array3d(dtype=wp.vec3),
):
    i, j = wp.tid()
    if mask[i, j] == 1:
        k = field.shape[2] - 2
        v = field[i, j, k]
        v[2] = scale * rates[1]
        field[i, j, k] = v


@wp.func
def _cell(i: int, j: int, k: int, m: int, z: int):
    return (i * m + j) * z + k


@wp.kernel
def _gather(rhs: wp.array3d(dtype=wp.vec2), load: wp.array(dtype=float)):
    i, j, k = wp.tid()
    load[_cell(i, j, k, rhs.shape[1], rhs.shape[2])] = rhs[i, j, k][0]


@wp.kernel
def _outflow(
    kind: wp.array3d(dtype=int),
    inv: wp.array3d(dtype=wp.vec3),
    x: wp.array(dtype=float),
    y: wp.array(dtype=float),
    out: wp.array(dtype=float),
    alpha: float,
    beta: float,
):
    i, j, k = wp.tid()
    z = kind.shape[2]
    row = kind.shape[1] * z
    c = _cell(i, j, k, kind.shape[1], z)
    v = 0.0
    if kind[i, j, k] == FREE:
        p = x[c]
        a = inv[i, j, k]
        v = (
            a[0] * (p - x[c + row])
            + a[1] * (p - x[c + z])
            + a[2] * (p - x[c + 1])
            + inv[i - 1, j, k][0] * (p - x[c - row])
            + inv[i, j - 1, k][1] * (p - x[c - z])
            + inv[i, j, k - 1][2] * (p - x[c - 1])
        )
    out[c] = alpha * v + beta * y[c]


class JetFlow(PressureFlow):
    """The pressure-driven water of `l4-bleed`, fed by the endoscope."""

    engine = "atlas-l4-perfusion/3"

    def __init__(self, box=Chamber(), *, jet=None, **settings):
        super().__init__(box, **settings)
        self.jet = jet or from_lens()
        self.aim = wp.vec3(*self.jet.aim)
        self.mask = wp.zeros(box.shape[:2], dtype=int, device=self.device)
        self.load = wp.zeros(math.prod(box.shape), dtype=float, device=self.device)
        self.finish = None
        self.finished = 0  # steps that sweeping alone did not solve
        self.levelled = False  # this step was solved again about zero

    def _stalled(self):
        """Conjugate gradients from the pressure that the sweeps have reached.

        While the burr plugs the first opening, the space below the lamina hangs
        on a few faces. Sweeps then need thousands of rounds to find its level.
        """
        self.levelled = False
        return self._finish()

    def _exhausted(self):
        """Take the level out of the pressure and solve this step once more.

        Only differences of the pressure move water. Its level is free, and it climbs
        a little with every step. After two minutes and a half it was fifty times as
        large as the differences, and 32 bits could not hold them any more.
        """
        if self.levelled:
            return super()._exhausted()
        self.levelled = True
        phi = self.phi.numpy().astype(float)
        bodies, n = label(self.kind.numpy() == FREE)
        level = np.append(0.0, mean(phi, bodies, np.arange(1, n + 1)))
        self.phi.assign((phi - level[bodies]).astype(np.float32))
        return self._finish()

    def _finish(self):
        self.finished += 1
        if not self.device.is_cuda:
            self._descend()
            return 0
        if self.finish is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self._descend()
            self.finish = capture.graph
        wp.capture_launch(self.finish)
        return 0

    def _descend(self):
        def outflow(x, y, out, alpha, beta):
            self._launch(_outflow, self.kind, self.inverse, x, y, out, alpha, beta)

        self._launch(_gather, self.rhs, self.load)
        n = self.load.size
        cg(
            LinearOperator((n, n), float, self.device, outflow),
            self.load,
            self.phi.flatten(),
            tol=0.0,
            atol=0.5 * self.box.pitch,  # half of the divergence that may remain
            maxiter=1000,
            check_every=0,
        )

    def _over(self, kernel, *args):
        self._launch(kernel, self.mask, *args, shape=self.box.shape[:2])

    def _boundary(self, stock, bc, target):
        super()._boundary(stock, bc, target)
        n, m, z = self.box.shape
        self._launch(_close, self.section, self.counts, shape=(m, z))
        self._launch(
            _open,
            self.kind,
            self.origin,
            self.box.pitch,
            wp.vec3(*self.jet.centre_mm, self.jet.radius_mm),
            self.aim,
            self.mask,
            self.counts,
            shape=(n, m),
        )

    def _name(self, mouth):
        super()._name(mouth)
        self._over(_label, self.ports, self.tally)

    def seed(self, parent):
        _, m, z = self.box.shape
        self._over(_fresh, z, m * z, parent)

    def _transport(self, travel, cold):
        super()._transport(travel, cold)
        n, m, _ = self.box.shape
        self._launch(
            _arrive,
            self.kind,
            self.mask,
            self.face,
            self.velocity,
            self.rates,
            self.aim,
            travel,
            self.drift,
            shape=(n, m, LAYERS),
        )

    def _predict(self, bc, dt):
        # The rotor pulls water toward `target`. The jet is no pull but a given
        # flow through the roof, so it joins after that.
        self._over(_set, self.rates, 0.0, self.target)
        super()._predict(bc, dt)
        self._over(_set, self.rates, 1.0, self.star)
