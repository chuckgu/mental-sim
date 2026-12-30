"""Diagnostic effective-density and suspension-viscosity carrier.

Projection and buoyancy use the same interpolated face mass. Excess shear
diffusion is split into exact, disjoint pair exchanges. All properties are
lagged one accepted interval. Relative particle drag still sees pure saline.
"""

from ..engine import wp
from .current import Chamber, FREE, _net
from .cut import GRAIN_KG_M3
from .momentum import _diffuse, _pump
from .reflection import Reflected
from .saline import GRAVITY, NU, RHO

JAM = 0.64  # random close packing assumption for the KD sensitivity test


@wp.kernel
def _mixture(
    kind: wp.array3d(dtype=int),
    suspended: wp.array3d(dtype=wp.int64),
    scale: float,
    prop: wp.array3d(dtype=wp.vec2),
):
    i, j, k = wp.tid()
    x = wp.vec2(1.0)
    if kind[i, j, k] == FREE and suspended[i, j, k] > wp.int64(0):
        fraction = float(suspended[i, j, k]) * scale
        x = wp.vec2(
            1.0 + (GRAIN_KG_M3 / RHO - 1.0) * fraction,
            wp.pow(1.0 - fraction / JAM, -2.5 * JAM),
        )
    prop[i, j, k] = x


@wp.kernel
def _predict(
    kind: wp.array3d(dtype=int),
    prop: wp.array3d(dtype=wp.vec2),
    drift: wp.array3d(dtype=wp.vec3),
    target: wp.array3d(dtype=wp.vec3),
    dt: float,
    h: float,
    inv: wp.array3d(dtype=wp.vec3),
    viscosity: wp.array3d(dtype=wp.vec3),
    star: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    a = wp.vec3(0.0)
    mu = wp.vec3(0.0)
    u = target[i, j, k]
    if kind[i, j, k] == FREE:
        c = wp.vec3i(i, j, k)
        x = prop[i, j, k]
        for axis in range(3):
            q = wp.vec3i(c)
            q[axis] += 1
            if kind[q[0], q[1], q[2]] == FREE:
                y = prop[q[0], q[1], q[2]]
                a[axis] = 2.0 / (x[0] + y[0])
                mu[axis] = 0.5 * (x[1] + y[1])
                u[axis] = _diffuse(kind, drift, c, axis, a[axis] * NU * dt / (h * h))
                if axis == 2:
                    # Remove the constant hydrostatic background of saline.
                    u[axis] -= dt * GRAVITY * (1.0 - a[axis])
    star[i, j, k] = u
    inv[i, j, k] = a
    viscosity[i, j, k] = mu


@wp.func
def _boundary_pair(
    kind: wp.array3d(dtype=int),
    c: wp.vec3i,
    axis: int,
    side: int,
    speed: float,
    blocked: float,
    alpha: float,
):
    mirror = False
    if side != axis and kind[c[0], c[1], c[2]] != FREE:
        q = wp.vec3i(c)
        q[axis] += 1
        mirror = kind[q[0], q[1], q[2]] != FREE
    if mirror:
        return speed * wp.exp(-2.0 * alpha)
    return wp.lerp(speed, blocked, 1.0 - wp.exp(-alpha))


@wp.kernel
def _exchange(
    kind: wp.array3d(dtype=int),
    inv: wp.array3d(dtype=wp.vec3),
    mu: wp.array3d(dtype=wp.vec3),
    velocity: wp.array3d(dtype=wp.vec3),
    side: int,
    parity: int,
    alpha: float,
):
    # No two threads write the same MAC site. Constrained faces stay fixed.
    i, j, k = wp.tid()
    p = wp.vec3i(i, j, k)
    p[side] = p[side] * 2 + parity
    if p[side] + 1 >= kind.shape[side]:
        return
    q = wp.vec3i(p)
    q[side] += 1
    x = mu[p[0], p[1], p[2]]
    y = mu[q[0], q[1], q[2]]
    if (
        wp.max(wp.max(x[0], x[1]), x[2]) <= 1.0
        and wp.max(wp.max(y[0], y[1]), y[2]) <= 1.0
    ):
        return
    a = inv[p[0], p[1], p[2]]
    b = inv[q[0], q[1], q[2]]
    u = velocity[p[0], p[1], p[2]]
    v = velocity[q[0], q[1], q[2]]
    for d in range(3):
        if x[d] > 1.0 or y[d] > 1.0:
            if a[d] > 0.0 and b[d] > 0.0:
                excess = (2.0 * x[d] * y[d]) / (x[d] + y[d]) - 1.0
                mass = a[d] + b[d]
                impulse = (v[d] - u[d]) * (1.0 - wp.exp(-alpha * excess * mass)) / mass
                u[d] += a[d] * impulse
                v[d] -= b[d] * impulse
            elif a[d] > 0.0:
                u[d] = _boundary_pair(
                    kind, q, d, side, u[d], v[d], alpha * (x[d] - 1.0) * a[d]
                )
            elif b[d] > 0.0:
                v[d] = _boundary_pair(
                    kind, p, d, side, v[d], u[d], alpha * (y[d] - 1.0) * b[d]
                )
    velocity[p[0], p[1], p[2]] = u
    velocity[q[0], q[1], q[2]] = v


@wp.kernel
def _rotor(
    coefficient: wp.array3d(dtype=wp.vec3),
    section: wp.array3d(dtype=int),
    target: wp.array3d(dtype=wp.vec3),
    lower: wp.vec3,
    tip: wp.vec3,
    h: float,
    turns_s: float,
    dt: float,
    star: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    drive = target[i, j, k]
    code = section[i, j, k]
    if code > 0:
        drive[wp.where(code == 3, 2, 0)] = 0.0
    if wp.dot(drive, drive) > 0.0:
        off = lower - tip + (wp.vec3(float(i), float(j), float(k)) - wp.vec3(0.5)) * h
        u = star[i, j, k]
        for a in range(3):
            if coefficient[i, j, k][a] > 0.0:
                u[a] = _pump(u[a], drive, off, a, h, turns_s, dt)
        star[i, j, k] = u


@wp.kernel
def _equation(
    kind: wp.array3d(dtype=int),
    star: wp.array3d(dtype=wp.vec3),
    inv: wp.array3d(dtype=wp.vec3),
    rhs: wp.array3d(dtype=wp.vec2),
    phi: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        rhs[i, j, k] = wp.vec2(0.0)
        phi[i, j, k] = 0.0
        return
    a = inv[i, j, k]
    u = inv[i - 1, j, k][0]
    v = inv[i, j - 1, k][1]
    w = inv[i, j, k - 1][2]
    diag = a[0] + a[1] + a[2] + u + v + w
    # Positive reciprocal for regular rows, negative for variable ones.
    # Isolated water cells have no divergence and no pressure coupling.
    diag_inv = 1.0 / wp.max(1.0e-10, diag) if diag > 0.0 else 1.0
    if (
        a[0] * (1.0 - a[0])
        + a[1] * (1.0 - a[1])
        + a[2] * (1.0 - a[2])
        + u * (1.0 - u)
        + v * (1.0 - v)
        + w * (1.0 - w)
        > 0.0
    ):
        diag_inv = -diag_inv
    rhs[i, j, k] = wp.vec2(-_net(star, i, j, k), diag_inv)


@wp.kernel
def _solve(
    rhs: wp.array3d(dtype=wp.vec2),
    phi: wp.array3d(dtype=float),
    inv: wp.array3d(dtype=wp.vec3),
    relax: float,
    color: int,
):
    x, j, k = wp.tid()
    i = 2 * x + ((j + k + color) & 1)
    if i >= phi.shape[0]:
        return
    data = rhs[i, j, k]
    if data[1] != 0.0:
        r = phi[i + 1, j, k]
        left = phi[i - 1, j, k]
        b = phi[i, j + 1, k]
        f = phi[i, j - 1, k]
        t = phi[i, j, k + 1]
        d = phi[i, j, k - 1]
        total = r + left + b + f + t + d
        if data[1] < 0.0:
            a = inv[i, j, k]
            total = (
                r * a[0]
                + left * inv[i - 1, j, k][0]
                + b * a[1]
                + f * inv[i, j - 1, k][1]
                + t * a[2]
                + d * inv[i, j, k - 1][2]
            )
        p = phi[i, j, k]
        phi[i, j, k] = p + relax * ((total + data[0]) * wp.abs(data[1]) - p)


@wp.kernel
def _project(
    kind: wp.array3d(dtype=int),
    star: wp.array3d(dtype=wp.vec3),
    phi: wp.array3d(dtype=float),
    inv: wp.array3d(dtype=wp.vec3),
    face: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    u = star[i, j, k]
    if kind[i, j, k] == FREE:
        p = phi[i, j, k]
        a = inv[i, j, k]
        u[0] += a[0] * (p - phi[i + 1, j, k])
        u[1] += a[1] * (p - phi[i, j + 1, k])
        u[2] += a[2] * (p - phi[i, j, k + 1])
    face[i, j, k] = u


class Mixture(Reflected):
    """Relative pressure uses the unladen saline density as reference."""

    def __init__(self, box=Chamber(), *, device=None):
        super().__init__(box, device=device)
        self.suspended = wp.zeros(box.shape, dtype=wp.int64, device=self.device)
        self.scale = 1.0e-8
        self.inverse = wp.zeros_like(self.face)
        self.viscosity = wp.zeros_like(self.face)
        self.properties = wp.zeros_like(self.rhs)

    def bind(self, concentration):
        self.suspended = concentration.suspended.reshape(self.box.shape)
        self.scale = concentration.scale

    def pair(self, axis, parity, dt):
        size = list(self.box.shape)
        size[axis] = size[axis] // 2
        self._launch(
            _exchange,
            self.kind,
            self.inverse,
            self.viscosity,
            self.star,
            axis,
            parity,
            dt * NU / self.box.pitch**2,
            shape=tuple(size),
        )

    def _predict(self, bc, dt):
        h = self.box.pitch
        self._launch(_mixture, self.kind, self.suspended, self.scale, self.properties)
        self._launch(
            _predict,
            self.kind,
            self.properties,
            self.drift,
            self.target,
            dt,
            h,
            self.inverse,
            self.viscosity,
            self.star,
        )
        # Symmetric composition of the six directional pair operators.
        for j in range(5):
            self.pair(j // 2, j % 2, dt * 0.5)
        self.pair(2, 1, dt)
        for j in reversed(range(5)):
            self.pair(j // 2, j % 2, dt * 0.5)
        if bc.rpm:
            self._launch(
                _rotor,
                self.inverse,
                self.section,
                self.target,
                self.origin,
                wp.vec3(*bc.tip),
                h,
                bc.rpm / 60.0,
                dt,
                self.star,
            )

    def _right_hand_side(self):
        self._launch(_equation, self.kind, self.star, self.inverse, self.rhs, self.phi)

    def _iterations(self, initial=False):
        n, m, z = self.box.shape
        for _ in range(2 if initial else self.block):
            for color in range(2):
                self._launch(
                    _solve,
                    self.rhs,
                    self.phi,
                    self.inverse,
                    1.0 if initial else self.relax,
                    color,
                    shape=((n + 1) // 2, m, z),
                )

    def _project_faces(self):
        self._launch(_project, self.kind, self.star, self.phi, self.inverse, self.face)
