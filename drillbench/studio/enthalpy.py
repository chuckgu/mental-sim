"""Conservative heat transport on the exact accepted faces used by Blood.

The reference enthalpy is zero at the incoming saline temperature. A flux
carries the reconstructed donor temperature times the heat capacity of the
actual transported mixture. It never treats a red pixel as a thermal source.
"""

from dataclasses import dataclass
import math
import numpy as np

from ..engine import wp
from .blood import BASE, Blood, _add, _donor, _flux, _move
from .current import FREE
from .thermometry import MAX_C, PROPERTIES, Tissue

WATER = PROPERTIES[Tissue.WATER].capacity_j_mm3_k
BLOOD = PROPERTIES[Tissue.BLOOD].capacity_j_mm3_k
DELTA = BLOOD / WATER - 1.0
_DIFF = wp.constant(wp.float64(DELTA))


@wp.kernel
def _wet(
    kind: wp.array3d(dtype=int),
    concentration: wp.array3d(dtype=wp.float64),
    volume: wp.array3d(dtype=wp.float64),
    t: wp.array3d(dtype=wp.float64),
    ledger: wp.array(dtype=wp.int64),
    base: wp.float64,
    head: wp.float64,
    stored_fraction: wp.float64,
):
    # Run before the occupancy transition in Blood._prepare.
    i, j, k = wp.tid()
    v = volume[i, j, k]
    one = wp.float64(1.0)
    if kind[i, j, k] != FREE:
        if v > wp.float64(0.0):
            released = v * (one + _DIFF * concentration[i, j, k]) * (t[i, j, k] - base)
            _add(ledger, 7, released)
            t[i, j, k] = base
    elif v == wp.float64(0.0):
        t[i, j, k] = head
        _add(ledger, 8, (one + _DIFF * stored_fraction) * (head - base))


@wp.kernel
def _carry(
    kind: wp.array3d(dtype=int),
    ports: wp.array3d(dtype=wp.vec3i),
    face: wp.array3d(dtype=wp.vec3),
    c: wp.array3d(dtype=wp.float64),
    v: wp.array3d(dtype=wp.float64),
    blood_flux: wp.array3d(dtype=wp.vec3d),
    params: wp.array(dtype=wp.float64),
    t: wp.array3d(dtype=wp.float64),
    base: wp.float64,
    reservoir: wp.array(dtype=wp.float64),
    ledger: wp.array(dtype=wp.int64),
    flux: wp.array3d(dtype=wp.vec3d),
    prior: wp.array3d(dtype=wp.float64),
):
    i, j, k = wp.tid()
    zero = wp.float64(0.0)
    before = v[i, j, k] * (wp.float64(1.0) + _DIFF * c[i, j, k])
    prior[i, j, k] = before * (t[i, j, k] - base)
    q = wp.vec3d(zero)
    speed = face[i, j, k]
    for d in range(3):
        if speed[d] != 0.0:
            u = wp.float64(speed[d]) * params[0]
            code = ports[i, j, k][d]
            if wp.float64(code) * u < zero:
                donor = base
                if wp.abs(code) >= 5:
                    donor = wp.float64(37.0)
                elif wp.abs(code) == 4:
                    donor = reservoir[0]
            else:
                donor = _donor(kind, t, i, j, k, d, u, code, base)
            # Sum capacities of the two transported constituents. In
            # particular, a port marked 5/6 supplies whole blood, not saline.
            energy = (u + _DIFF * blood_flux[i, j, k][d]) * (donor - base)
            q[d] = energy
            if code > 0:
                _add(ledger, code, energy)
            elif code < 0:
                _add(ledger, -code, -energy)
    flux[i, j, k] = q


@wp.kernel
def _recover(
    kind: wp.array3d(dtype=int),
    c: wp.array3d(dtype=wp.float64),
    v: wp.array3d(dtype=wp.float64),
    t: wp.array3d(dtype=wp.float64),
    base: wp.float64,
    flux: wp.array3d(dtype=wp.vec3d),
    prior: wp.array3d(dtype=wp.float64),
    invalid: wp.array(dtype=int),
    maximum: wp.float64,
):
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        return
    out = flux[i, j, k]
    delta = (
        (out[0] - flux[i - 1, j, k][0])
        + (out[1] - flux[i, j - 1, k][1])
        + (out[2] - flux[i, j, k - 1][2])
    )
    after = v[i, j, k] * (wp.float64(1.0) + _DIFF * c[i, j, k])
    temp = base + (prior[i, j, k] - delta) / after
    eps = wp.float64(1.0e-9)
    if not (temp >= base - eps and temp <= maximum + eps):
        wp.atomic_max(invalid, 0, 1)
    t[i, j, k] = temp


@dataclass(frozen=True, slots=True)
class Ledger:
    """Energy in J relative to the incoming saline. Positive ports are exports."""

    initial_j: float
    wall_j: float
    vein_j: float
    liquid_j: float
    storage_j: float
    portal_j: float
    aspirated_j: float
    reverse_j: float
    displaced_j: float
    returned_j: float

    @property
    def released_j(self):
        return self.wall_j + self.vein_j

    @property
    def exported_j(self):
        return math.fsum((self.portal_j, self.aspirated_j, self.reverse_j))

    @property
    def residual_j(self):
        """Zero for advection alone, paid back by external heating in a coupled run."""
        return math.fsum(
            (
                self.initial_j,
                self.released_j,
                -self.liquid_j,
                -self.storage_j,
                -self.exported_j,
            )
        )

    @property
    def relative(self):
        return abs(self.residual_j) / max(
            1e-15,
            self.initial_j + self.released_j,
            self.liquid_j + self.storage_j,
            self.exported_j,
        )


class Heat:
    """Device fields and one enthalpy ledger. No second fluid or blood solver."""

    # The RF extension carries total specific enthalpy divided by capacity.
    maximum = MAX_C

    def __init__(self, b, base, initial):
        f = b.water
        self.base = base
        self.scale = WATER * f.box.pitch**3
        self.temperature = wp.zeros_like(b.concentration)
        self.temperature.assign(initial)
        self.prior = wp.empty_like(self.temperature)
        self.flux = wp.empty_like(b.flux)
        self.reservoir = wp.zeros(1, dtype=wp.float64, device=f.device)
        self.ledger = f.slate.array(18, wp.int64)
        self.invalid = f.slate.array(1, wp.int32)
        self.amounts = np.zeros(9)
        self.storage = 0.0
        self.initial = self.content(b)

    def content(self, b):
        capacity = b.volume.numpy() * (1.0 + DELTA * b.concentration.numpy())
        return (
            float(np.sum(capacity * (self.temperature.numpy() - self.base)))
            * self.scale
        )

    def collect(self, values):
        if values(self.invalid)[0]:
            raise FloatingPointError("Liquid temperature escaped advective bounds")
        parts = values(self.ledger).reshape(-1, 2)
        change = (parts[:, 0].astype(float) + parts[:, 1] / BASE) * (self.scale / BASE)
        self.amounts += change
        self.storage += change[4] + change[7] - change[8]

    def prepare(self, b):
        # The compliance compartment stores a single well-mixed enthalpy.
        if not b.capacity > 0.0:
            raise RuntimeError("Empty compliant space")
        fraction = b.stored / b.capacity
        temperature = self.base + self.storage / (
            1000 * WATER * b.capacity * (1.0 + DELTA * fraction)
        )
        if not self.base - 1e-9 <= temperature <= self.maximum + 1e-9:
            raise FloatingPointError("Heat buffer out of range")
        self.reservoir.fill_(temperature)
        self.ledger.zero_()
        self.invalid.zero_()
        f = b.water
        f._launch(
            _wet,
            f.kind,
            b.concentration,
            b.volume,
            self.temperature,
            self.ledger,
            wp.float64(self.base),
            wp.float64(temperature),
            wp.float64(fraction),
        )

    def step(self, b):
        f = b.water
        f._launch(
            _flux, f.kind, f.ports, f.face, b.concentration, b.params, b.ledger, b.flux
        )
        f._launch(
            _carry,
            f.kind,
            f.ports,
            f.face,
            b.concentration,
            b.volume,
            b.flux,
            b.params,
            self.temperature,
            wp.float64(self.base),
            self.reservoir,
            self.ledger,
            self.flux,
            self.prior,
        )
        f._launch(
            _move,
            f.kind,
            f.face,
            b.concentration,
            b.volume,
            b.div,
            b.flux,
            b.params,
            b.bounds,
        )
        f._launch(
            _recover,
            f.kind,
            b.concentration,
            b.volume,
            self.temperature,
            wp.float64(self.base),
            self.flux,
            self.prior,
            self.invalid,
            wp.float64(self.maximum),
        )

    def ledger_j(self, b):
        q = self.amounts
        return Ledger(
            self.initial,
            -q[5],
            -q[6],
            self.content(b),
            self.storage,
            q[2],
            q[3],
            q[1],
            q[7],
            q[8],
        )


class Carrier(Blood):
    """Thermal extension. Cold steps take the original code path, even in graphs."""

    heat_type = Heat

    def __init__(self, water):
        super().__init__(water)
        self.heat = None
        self._bootstrap_ml = None

    def warm(self, saline_c, *, initial_c=None):
        if self.heat is not None or self.water.pose is None:
            raise RuntimeError("Attach once, after hydraulic geometry")
        base = float(saline_c)
        if not 0.0 < base <= 37.0:
            raise ValueError("Temperature outside the saline model")
        f = self.water
        initial = base if initial_c is None else initial_c
        initial = np.broadcast_to(initial, f.box.shape).astype(
            np.float64, copy=True, order="C"
        )
        if not np.all((initial >= base) & (initial <= MAX_C)):
            raise ValueError("Invalid liquid state")
        if self.pending is not None:
            self._collect(f.slate.read())
        if not self.active:
            self.seed(np.zeros(f.box.shape))
            self._bootstrap_ml = int(self.volume.numpy().sum()) * self.cell
        initial[self.volume.numpy() == 0] = base
        self.heat = self.heat_type(self, base, initial)
        # Cold graphs contain only the blood kernels.
        self.graphs.clear()
        return self.heat

    def _collect(self, values):
        if self.pending is not None and self.heat is not None:
            self.heat.collect(values)
        super()._collect(values)

    def advance(self, dt):
        if self.heat is not None:
            f = self.water
            if dt != f.last_dt or dt <= 0.0:
                raise ValueError("Thermal and hydraulic intervals must agree")
            if self.pending is not None:
                self._collect(f.values if self.known == f.steps else f.slate.read())
            if self._bootstrap_ml is not None:
                # Match Blood.seed at first accepted pressure, using the
                # measured storage flux rather than a nominal clamp value.
                self.capacity = (
                    self.target_ml - self._bootstrap_ml - f.outward[3] * dt / 60.0
                )
                self._bootstrap_ml = None
            self.heat.prepare(self)
        super().advance(dt)

    def _one(self):
        if self.heat is None:
            super()._one()
        else:
            self.heat.step(self)

    def energy(self):
        if self.heat is None:
            raise RuntimeError("Heat transport is off")
        if self.pending is not None:
            self._collect(self.water.slate.read())
        return self.heat.ledger_j(self)
