"""Conservative cell heat balance on the same mm coordinates as the surgical fixtures.

Each positive face has one conductance in W/K, used by both adjacent cells.
Heat transfer to a prescribed bath is a separate, signed boundary transaction.
Temperatures are in Celsius. Thermodynamic rates use absolute temperature.
"""

from dataclasses import dataclass
import math
import numpy as np
from ..engine import wp
from .thermometry import (
    A,
    ACTIVATION,
    KELVIN,
    R_GAS,
    NEURAL_K,
    NEURAL_SECONDS,
    MAX_C,
    PROPERTIES,
    Tissue,
)


def disk(x, y, pitch_mm, radius_mm):
    """Exact area fraction of a disk in each square, x,y are relative centres."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = radius_mm
    if not (pitch_mm > 0 and r > 0 and math.isfinite(pitch_mm + r)) or any(
        q.ndim != 1 or not np.isfinite(q).all() for q in [x, y]
    ):
        raise ValueError("Expected finite coordinates and positive lengths")

    def primitive(u):
        return 0.5 * (
            u * np.sqrt(np.maximum(0.0, r * r - u * u)) + r * r * np.arcsin(u / r)
        )

    def quadrant(a, b):
        u, v = np.minimum(abs(a), r), np.minimum(abs(b), r)
        w = np.minimum(u, np.sqrt(np.maximum(0.0, r * r - v * v)))
        return np.sign(a * b) * (w * v + primitive(u) - primitive(w))

    a = x[:, None]
    b = y[None, :]
    h = pitch_mm * 0.5
    overlap = (
        quadrant(a + h, b + h)
        - quadrant(a + h, b - h)
        - quadrant(a - h, b + h)
        + quadrant(a - h, b - h)
    ) / pitch_mm**2
    return np.clip(overlap, 0.0, 1.0)


def surface_conductance(k, pitch_mm, h):
    """One solid half-cell in series with a surface film, W/K for the entire face."""
    if (
        not math.isfinite(pitch_mm)
        or pitch_mm <= 0
        or not np.all(np.asarray(k) > 0)
        or not np.all(np.asarray(h) > 0)
    ):
        raise ValueError("Invalid wall conductance")
    length = pitch_mm * 1e-3
    return length**2 / (length * 0.5 / np.asarray(k) + 1.0 / np.asarray(h))


def arrays(labels, dx):
    """Assemble stationary solid capacities (J/K) and face conductances (W/K)."""
    a = np.asarray(labels)
    if (
        not math.isfinite(dx)
        or dx <= 0
        or a.ndim != 3
        or a.dtype.kind not in "iu"
        or not a.size
        or np.any(a < 0)
        or np.any(a >= len(Tissue))
        or not np.any(a)
    ):
        raise ValueError("Expected a 3D material grid")
    c = np.zeros(len(Tissue))
    k = np.zeros_like(c)
    for key, p in PROPERTIES.items():
        c[key] = p.capacity_j_mm3_k * dx**3
        k[key] = p.conductivity * dx * 1.0e-3
    weight = c[a]
    conductivity = k[a]
    link = np.zeros((*a.shape, 3))
    for d in range(3):
        v = np.moveaxis(conductivity, d, 0)
        left, right = v[:-1], v[1:]
        face = np.moveaxis(link[..., d], d, 0)[:-1]
        np.divide(2.0 * left * right, left + right, where=(left + right) > 0, out=face)
    return weight, link


def max_step(capacity, link, boundary):
    outgoing = link.sum(axis=3) + boundary
    for d in range(3):
        np.moveaxis(outgoing, d, 0)[1:] += np.moveaxis(link[..., d], d, 0)[:-1]
    active = outgoing > 0
    if not active.any():
        return math.inf
    return float(np.min(capacity[active] / outgoing[active]))


_FIRST_SOLID = wp.constant(int(Tissue.VESSEL))
_ABS = wp.constant(wp.float64(KELVIN))
_CEILING = wp.constant(wp.float64(MAX_C))
_J = wp.constant(wp.float64(math.log(A)))
_E = wp.constant(wp.float64(ACTIVATION / R_GAS))
_N = wp.constant(wp.float64(NEURAL_K))
_INV = wp.constant(wp.float64(1.0 / (KELVIN + 50.0)))
_RATE = wp.constant(wp.float64(1.0 / NEURAL_SECONDS))


@wp.kernel
def _transfer(
    t: wp.array3d(dtype=wp.float64),
    cap: wp.array3d(dtype=wp.float64),
    face: wp.array3d(dtype=wp.vec3d),
    wall: wp.array3d(dtype=wp.float64),
    share: wp.array3d(dtype=wp.float64),
    material: wp.array3d(dtype=int),
    dt: wp.float64,
    power: wp.float64,
    bath: wp.float64,
    active: int,
    next_temperature: wp.array3d(dtype=wp.float64),
    omega: wp.array3d(dtype=wp.float64),
    dose: wp.array3d(dtype=wp.float64),
    vapor: wp.array3d(dtype=wp.float64),
    external: wp.array3d(dtype=wp.float64),
):
    i, j, k = wp.tid()
    here = wp.vec3i(i, j, k)
    temp = t[i, j, k]
    amount = cap[i, j, k]
    if amount <= wp.float64(0.0):
        next_temperature[i, j, k] = temp
        return
    gain = wall[i, j, k] * (bath - temp)
    external[i, j, k] += dt * gain
    watts = share[i, j, k] * power + gain
    for axis in range(3):
        q = wp.vec3i(here)
        if here[axis] > 0:
            q[axis] = here[axis] - 1
            watts += face[q[0], q[1], q[2]][axis] * (t[q[0], q[1], q[2]] - temp)
        if here[axis] + 1 < t.shape[axis]:
            q[axis] = here[axis] + 1
            watts += face[i, j, k][axis] * (t[q[0], q[1], q[2]] - temp)
    target = temp + dt * watts / amount
    if target > _CEILING:
        vapor[i, j, k] += (target - _CEILING) * amount
        target = _CEILING
    next_temperature[i, j, k] = target
    # Do not attach thermal dose to the fluid, and preserve the exact sham.
    if active == 1 and material[i, j, k] >= _FIRST_SOLID:
        inv = wp.float64(1.0) / (_ABS + wp.float64(0.5) * (temp + target))
        omega[i, j, k] += dt * wp.exp(_J - _E * inv)
        dose[i, j, k] += dt * _RATE * wp.exp(_N * (_INV - inv))


@dataclass(frozen=True, slots=True)
class Balance:
    input_j: float
    boundary_j: float
    stored_j: float
    evaporative_j: float

    @property
    def residual_j(self):
        return math.fsum(
            (self.input_j, self.boundary_j, -self.stored_j, -self.evaporative_j)
        )

    @property
    def relative(self):
        return abs(self.residual_j) / max(
            self.input_j,
            abs(self.boundary_j),
            abs(self.stored_j),
            self.evaporative_j,
            1e-15,
        )


class Field:
    """3D heat field. Default boundaries are insulated. Use explicit wall impulses."""

    def __init__(self, labels, pitch_mm, temperature_c=37.0, *, device="cpu"):
        cap, g = arrays(labels, pitch_mm)
        self.dx = pitch_mm
        self.shape = cap.shape
        self.device = wp.get_device(device)
        c = np.broadcast_to(temperature_c, self.shape).astype(np.float64, copy=True)
        if not np.all((c >= 0) & (c <= MAX_C)):
            raise ValueError("Invalid initial temperature")
        self.host_capacity = cap
        self.host_links = g
        self.initial = c

        # Copy even on CPU. The ping-pong destination must not alias the baseline.
        def field(x, dtype=wp.float64):
            return wp.array(
                np.ascontiguousarray(x), dtype=dtype, device=self.device, copy=True
            )

        self.temperature = field(c.copy())
        self.second = wp.empty_like(self.temperature)
        self.capacity = field(cap.copy())
        self.faces = field(g, wp.vec3d)
        self.material = field(np.asarray(labels, dtype=np.int32), int)
        self.wall = wp.zeros_like(self.temperature)
        self.share = wp.zeros_like(self.temperature)
        self.omega = wp.zeros_like(self.temperature)
        self.dose = wp.zeros_like(self.temperature)
        self.vapor = wp.zeros_like(self.temperature)
        self.external = wp.zeros_like(self.temperature)
        self.maximum_dt = max_step(cap, g, 0.0)
        self.input_j = 0.0
        self.has_source = False

    def _check(self, x):
        a = np.asarray(x, dtype=np.float64)
        if (
            a.shape != self.shape
            or not np.isfinite(a).all()
            or (a < 0).any()
            or np.any((self.host_capacity == 0) & (a > 0))
        ):
            raise ValueError("Invalid exchange area or power map")
        return a

    def source(self, distribution):
        a = self._check(distribution)
        s = float(np.sum(a))
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError("An input needs a nonempty absorption region")
        self.share.assign(np.ascontiguousarray(a / s))
        self.has_source = True

    def boundary(self, watts_per_k):
        a = self._check(watts_per_k)
        self.maximum_dt = max_step(self.host_capacity, self.host_links, a)
        self.wall.assign(np.ascontiguousarray(a))

    def advance(self, dt, power_w, *, bath_c=25.0):
        if (
            not 0.0 < dt <= self.maximum_dt
            or not math.isfinite(dt + power_w)
            or not 0 <= bath_c <= MAX_C
            or power_w < 0
            or (power_w > 0 and not self.has_source)
        ):
            raise ValueError("Invalid heat step, load or explicit stability limit")
        drive = self.input_j + power_w * dt
        wp.launch(
            _transfer,
            dim=self.shape,
            inputs=[
                self.temperature,
                self.capacity,
                self.faces,
                self.wall,
                self.share,
                self.material,
                wp.float64(dt),
                wp.float64(power_w),
                wp.float64(bath_c),
                int(drive > 0.0),
                self.second,
                self.omega,
                self.dose,
                self.vapor,
                self.external,
            ],
            device=self.device,
        )
        self.temperature, self.second = self.second, self.temperature
        self.input_j = drive

    def balance(self):
        return Balance(
            self.input_j,
            float(self.external.numpy().sum()),
            float(
                np.sum((self.temperature.numpy() - self.initial) * self.host_capacity)
            ),
            float(self.vapor.numpy().sum()),
        )
