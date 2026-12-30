"""Momentum predictor for the submerged MAC projection.

Transport every velocity component, including the rotating tool's wake.
The sampled unconfined disk is a local drive target with a relaxation time.
It is never added continuously as a velocity increment.
"""

from ..engine import wp
from .current import Chamber, Fluid, FREE
from .lamina import RADIUS
from .saline import NU


@wp.func
def _normal(field: wp.array3d(dtype=wp.vec3), point: wp.vec3, axis: int):
    # Interpolate on the grid staggered in the component's own direction.
    x = wp.vec3(point)
    x[axis] -= 0.5
    i = wp.vec3i()
    for a in range(3):
        x[a] = wp.clamp(x[a], 0.0, float(field.shape[a] - 2))
        i[a] = int(x[a])
        x[a] -= float(i[a])
    b = i[0]
    c = i[1]
    d = i[2]
    # Blend contiguous z neighbours first.
    low = wp.lerp(field[b, c, d][axis], field[b, c, d + 1][axis], x[2])
    m = wp.lerp(field[b, c + 1, d][axis], field[b, c + 1, d + 1][axis], x[2])
    n = wp.lerp(field[b + 1, c, d][axis], field[b + 1, c, d + 1][axis], x[2])
    r = wp.lerp(field[b + 1, c + 1, d][axis], field[b + 1, c + 1, d + 1][axis], x[2])
    return wp.lerp(wp.lerp(low, m, x[1]), wp.lerp(n, r, x[1]), x[0])


@wp.func
def _at_point(field: wp.array3d(dtype=wp.vec3), x: wp.vec3):
    return wp.vec3(_normal(field, x, 0), _normal(field, x, 1), _normal(field, x, 2))


@wp.func
def _from_upstream(
    field: wp.array3d(dtype=wp.vec3),
    kind: wp.array3d(dtype=int),
    start: wp.vec3,
    walk: wp.vec3,
    axis: int,
):
    # Avoid importing momentum from behind a thin object when the advective
    # displacement spans several cells. Clip at entry to the inlet plane.
    span = wp.max(wp.abs(walk[0]), wp.max(wp.abs(walk[1]), wp.abs(walk[2])))
    n = int(wp.ceil(2.0 * span))
    if n > 1:
        for i in range(1, n + 1):
            mid = start + walk * (float(i) / float(n))
            if mid[0] <= 0.5:
                x = start + walk * ((0.5 - start[0]) / walk[0])
                return _normal(field, x, axis)
            q = wp.vec3i(int(mid[0] + 0.5), int(mid[1] + 0.5), int(mid[2] + 0.5))
            if (
                q[0] >= kind.shape[0] - 1
                or q[1] <= 0
                or q[1] >= kind.shape[1] - 1
                or q[2] <= 0
                or q[2] >= kind.shape[2] - 1
            ):
                return 0.0
            if kind[q[0], q[1], q[2]] != FREE:
                return 0.0
    return _normal(field, start + walk, axis)


@wp.kernel
def _trace(
    kind: wp.array3d(dtype=int),
    field: wp.array3d(dtype=wp.vec3),
    centre: wp.array3d(dtype=wp.vec3),
    target: wp.array3d(dtype=wp.vec3),
    travel: float,
    out: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    result = target[i, j, k]
    if kind[i, j, k] == FREE:
        speed = field[i, j, k]
        start = centre[i, j, k]
        for a in range(3):
            across = wp.vec3i(i, j, k)
            across[a] += 1
            if kind[across[0], across[1], across[2]] == FREE:
                pos = wp.vec3(float(i), float(j), float(k))
                pos[a] += 0.5
                u = 0.5 * (start + centre[across[0], across[1], across[2]])
                u[a] = speed[a]
                half = pos - (0.5 * travel) * u
                # Midpoint backtrace of the complete old velocity, sampled at
                # the destination's staggered location.
                drift = -travel * _at_point(field, half)
                result[a] = _from_upstream(field, kind, pos, drift, a)
    out[i, j, k] = result


@wp.func
def _diffuse(
    kind: wp.array3d(dtype=int),
    field: wp.array3d(dtype=wp.vec3),
    c: wp.vec3i,
    axis: int,
    alpha: float,
):
    # Flux through the six sides of the momentum control volume. A solid side
    # parallel to the component is a half cell away (odd no-slip extension).
    value = field[c[0], c[1], c[2]][axis]
    lap = float(0.0)
    for direction in range(6):
        side = direction / 2
        q = wp.vec3i(c)
        q[side] += 2 * (direction % 2) - 1
        neighbor = field[q[0], q[1], q[2]][axis]
        if side != axis:
            r = wp.vec3i(q)
            r[axis] += 1
            if kind[q[0], q[1], q[2]] != FREE and kind[r[0], r[1], r[2]] != FREE:
                neighbor = -value
        lap += neighbor - value
    return value + alpha * lap


@wp.func
def _pump(
    speed: float,
    drive: wp.vec3,
    offset: wp.vec3,
    a: int,
    h: float,
    turns_s: float,
    dt: float,
):
    # One turn near the sphere, a local traversal time for the pumping
    # envelope farther out. Both time scales are assumed.
    if turns_s > 0.0 and wp.dot(drive, drive) > 0.0:
        arm = wp.vec3(offset)
        arm[a] += 0.5 * h
        distance = wp.max(0.0, wp.length(arm) - RADIUS - 0.5 * h)
        rate = wp.max(wp.length(drive) / RADIUS, turns_s * wp.exp(-distance / h))
        return wp.lerp(speed, drive[a], 1.0 - wp.exp(-dt * rate))
    return speed


@wp.kernel
def _stress(
    kind: wp.array3d(dtype=int),
    section: wp.array3d(dtype=int),
    drift: wp.array3d(dtype=wp.vec3),
    target: wp.array3d(dtype=wp.vec3),
    lower: wp.vec3,
    tip: wp.vec3,
    h: float,
    turns_s: float,
    dt: float,
    star: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    template = target[i, j, k]
    next_velocity = template
    # Only the normal component at a prescribed port is an exterior flux.
    # It must not drive a tangential relaxation when the rotor is spinning.
    drive = wp.vec3(template)
    code = section[i, j, k]
    if code > 0:
        drive[wp.where(code == 3, 2, 0)] = 0.0
    if kind[i, j, k] == FREE:
        c = wp.vec3i(i, j, k)
        offset = (
            lower - tip + (wp.vec3(float(i), float(j), float(k)) - wp.vec3(0.5)) * h
        )
        for a in range(3):
            right = wp.vec3i(c)
            right[a] += 1
            if kind[right[0], right[1], right[2]] == FREE:
                speed = _diffuse(kind, drift, c, a, NU * dt / (h * h))
                next_velocity[a] = _pump(speed, drive, offset, a, h, turns_s, dt)
    star[i, j, k] = next_velocity


class Momentum(Fluid):
    """History-dependent liquid. Use None for unchanged bone geometry."""

    def __init__(self, box=Chamber(), *, device=None, convection=True):
        self.convection = convection
        super().__init__(box, device=device)
        self.target = wp.zeros_like(self.star)
        self.drift = wp.zeros_like(self.star)

    def _transport(self, travel, cold):
        self._launch(
            _trace, self.kind, self.face, self.velocity, self.target, travel, self.drift
        )

    def _predict(self, bc, dt):
        h = self.box.pitch
        self._launch(
            _stress,
            self.kind,
            self.section,
            self.drift,
            self.target,
            self.origin,
            wp.vec3(*bc.tip),
            h,
            bc.rpm / 60.0,
            dt,
            self.star,
        )

    def update(self, stock, bc, *, dt=0.001, reset=False, iterations=None):
        h = self.box.pitch
        if not (0.0 < dt <= 0.002 and NU * dt / h**2 <= 0.12):
            raise ValueError("Unsafe explicit diffusion step")
        cold = reset or self.first
        if cold:
            self.phi.zero_()
            self.velocity.zero_()
            self.face.zero_()
        if cold or stock is not None or bc != self.bc:
            self._boundary(stock, bc, self.target)
        self._transport(dt / h if self.convection else 0.0, cold)
        self._predict(bc, dt)
        self._balance(
            bc, cold, self.block if not cold and iterations is None else iterations
        )
