"""Transport the pressure-reflected field with a bounded MacCormack correction.

Use the divergence-free MAC velocity for both characteristic traces. Only
the transported components carry the previous pressure impulse. One projection
per interval, as in the uncorrected method.
"""

from ..engine import wp
from .current import Chamber, FREE
from .momentum import Momentum, _at_point, _normal


@wp.kernel
def _carry(
    kind: wp.array3d(dtype=int),
    old: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    star: wp.array3d(dtype=wp.vec3),
    target: wp.array3d(dtype=wp.vec3),
    theta: float,
    transported: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    u = target[i, j, k]
    if kind[i, j, k] == FREE:
        a = face[i, j, k]
        b = star[i, j, k]
        for axis in range(3):
            q = wp.vec3i(i, j, k)
            q[axis] += 1
            if kind[q[0], q[1], q[2]] == FREE:
                u[axis] = a[axis]
                if (
                    theta > 0.0
                    and old[i, j, k] == FREE
                    and old[q[0], q[1], q[2]] == FREE
                ):
                    u[axis] = a[axis] + theta * (a[axis] - b[axis])
    transported[i, j, k] = u


@wp.func
def _foot(
    kind: wp.array3d(dtype=int),
    origin: wp.vec3,
    step: wp.vec3,
):
    # A free internal MAC face is surrounded by two free half cells.
    # Flag the inlet (0), a wall/sink (-1), or a fully interior trace (+1).
    span = wp.max(wp.abs(step[0]), wp.max(wp.abs(step[1]), wp.abs(step[2])))
    if span >= 0.5:
        n = int(wp.ceil(2.0 * span))
        for j in range(1, n + 1):
            p = origin + step * (float(j) / float(n))
            if p[0] <= 0.5:
                x = origin + step * ((0.5 - origin[0]) / step[0])
                return wp.vec4(x[0], x[1], x[2], 0.0)
            a = int(p[0] + 0.5)
            b = int(p[1] + 0.5)
            c = int(p[2] + 0.5)
            if (
                a >= kind.shape[0] - 1
                or b <= 0
                or b >= kind.shape[1] - 1
                or c <= 0
                or c >= kind.shape[2] - 1
            ):
                return wp.vec4(0.0, 0.0, 0.0, -1.0)
            if kind[a, b, c] != FREE:
                return wp.vec4(0.0, 0.0, 0.0, -1.0)
    end = origin + step
    return wp.vec4(end[0], end[1], end[2], 1.0)


@wp.func
def _trace_face(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    centre: wp.array3d(dtype=wp.vec3),
    cell: wp.vec3i,
    other: wp.vec3i,
    axis: int,
    dt_h: float,
):
    i = cell[0]
    j = cell[1]
    k = cell[2]
    pos = wp.vec3(float(i), float(j), float(k))
    pos[axis] += 0.5
    u = 0.5 * (centre[i, j, k] + centre[other[0], other[1], other[2]])
    u[axis] = face[i, j, k][axis]
    half = _foot(kind, pos, (-0.5 * dt_h) * u)
    if half[3] <= 0.0:
        return half
    mid = wp.vec3(half[0], half[1], half[2])
    return _foot(kind, pos, -dt_h * _at_point(face, mid))


@wp.func
def _envelope(
    field: wp.array3d(dtype=wp.vec3),
    pos: wp.vec3,
    axis: int,
):
    q = wp.vec3(pos)
    q[axis] -= 0.5
    i = wp.clamp(int(q[0]), 0, field.shape[0] - 2)
    j = wp.clamp(int(q[1]), 0, field.shape[1] - 2)
    k = wp.clamp(int(q[2]), 0, field.shape[2] - 2)
    lo = float(1.0e30)
    hi = float(-1.0e30)
    for corner in range(8):
        v = field[i + (corner >> 2), j + ((corner >> 1) & 1), k + (corner & 1)][axis]
        lo = wp.min(lo, v)
        hi = wp.max(hi, v)
    return wp.vec2(lo, hi)


@wp.kernel
def _forward(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    centre: wp.array3d(dtype=wp.vec3),
    target: wp.array3d(dtype=wp.vec3),
    material: wp.array3d(dtype=wp.vec3),
    travel: float,
    predicted: wp.array3d(dtype=wp.vec3),
    lower: wp.array3d(dtype=wp.vec3),
    upper: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    v = target[i, j, k]
    lo = wp.vec3(0.0)
    hi = wp.vec3(0.0)
    if kind[i, j, k] == FREE:
        c = wp.vec3i(i, j, k)
        for a in range(3):
            q = wp.vec3i(c)
            q[a] += 1
            if kind[q[0], q[1], q[2]] == FREE:
                x = _trace_face(kind, face, centre, c, q, a, travel)
                p = wp.vec3(x[0], x[1], x[2])
                if x[3] < 0.0:
                    v[a] = 0.0
                else:
                    v[a] = _normal(material, p, a)
                    if x[3] > 0.0:
                        limits = _envelope(material, p, a)
                        lo[a] = limits[0]
                        hi[a] = limits[1]
    predicted[i, j, k] = v
    lower[i, j, k] = lo
    upper[i, j, k] = hi


@wp.kernel
def _reverse(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    centre: wp.array3d(dtype=wp.vec3),
    material: wp.array3d(dtype=wp.vec3),
    travel: float,
    predicted: wp.array3d(dtype=wp.vec3),
    lower: wp.array3d(dtype=wp.vec3),
    upper: wp.array3d(dtype=wp.vec3),
    corrected: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    v = predicted[i, j, k]
    lo = lower[i, j, k]
    hi = upper[i, j, k]
    c = wp.vec3i(i, j, k)
    # Equal bounds denote constant data or a boundary-limited predictor.
    for a in range(3):
        if hi[a] > lo[a]:
            q = wp.vec3i(c)
            q[a] += 1
            x = _trace_face(kind, face, centre, c, q, a, -travel)
            if x[3] > 0.0:
                back = _normal(predicted, wp.vec3(x[0], x[1], x[2]), a)
                v[a] = wp.clamp(
                    v[a] + 0.5 * (material[i, j, k][a] - back), lo[a], hi[a]
                )
    corrected[i, j, k] = v


class Reflected(Momentum):
    """Selectable homogeneous controls for pressure reflection and interpolation."""

    def __init__(self, box=Chamber(), *, device=None, damping=0.9, reset_impulse=True):
        super().__init__(box, device=device)
        if not 0.0 <= damping <= 1.0:
            raise ValueError("Invalid pressure reflection")
        self.damping = damping
        self.reset_impulse = reset_impulse
        self.skip = True
        self.theta = 0.0
        self.last_dt = None
        self.previous_phi = wp.zeros_like(self.phi)
        self.before = wp.zeros_like(self.kind)
        self.material = wp.zeros_like(self.star)
        self.predicted = wp.zeros_like(self.star)
        self.lower = wp.zeros_like(self.star)
        self.upper = wp.zeros_like(self.star)
        self.changed = False

    def update(self, stock, bc, *, dt=0.001, reset=False, iterations=None):
        # A change in imposed flux produces an impulse in this projection.
        # Do not feed that impulse into the following transport interval.
        reset_next = (
            reset
            or self.first
            or any(
                getattr(bc, k) != getattr(self.bc, k)
                for k in ("irrigation", "suction", "rpm")
            )
        )
        self.theta = (
            0.0
            if reset or self.first or (self.skip and self.reset_impulse)
            else self.damping
        )
        wp.copy(self.previous_phi, self.phi)
        super().update(stock, bc, dt=dt, reset=reset, iterations=iterations)
        self.last_dt = dt
        self.skip = reset_next

    def pressure_over_density(self):
        """Kinematic pressure in mm²/s². Only differences within a connected
        liquid region are meaningful. No absolute pressure calibration.
        """
        if self.last_dt is None:
            raise RuntimeError("No projected interval")
        impulse = (
            self.theta * self.previous_phi.numpy().astype(float) + self.phi.numpy()
        )
        return impulse * self.box.pitch / self.last_dt

    def _boundary(self, stock, bc, target):
        wp.copy(self.before, self.kind)
        self.changed = True
        super()._boundary(stock, bc, target)

    def _transport(self, travel, cold):
        old = self.before if self.changed else self.kind
        self._launch(
            _carry,
            self.kind,
            old,
            self.face,
            self.star,
            self.target,
            self.theta,
            self.material,
        )
        self.changed = False
        self._launch(
            _forward,
            self.kind,
            self.face,
            self.velocity,
            self.target,
            self.material,
            travel,
            self.predicted,
            self.lower,
            self.upper,
        )
        self._launch(
            _reverse,
            self.kind,
            self.face,
            self.velocity,
            self.material,
            travel,
            self.predicted,
            self.lower,
            self.upper,
            self.drift,
        )
