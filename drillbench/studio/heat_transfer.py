"""Face conduction between a solid lattice and the moving blood/saline mixture.

The lattice may extend below the bottom of the flow box. The other two
axes and pitch coincide. The pose of the *solid* is fixed during a pulse.
Instrument masks and wet cells may change on each accepted hydraulic step.
"""

from dataclasses import dataclass
import math
import numpy as np
from ..engine import wp
from .bioheat import Field
from .current import FREE
from .enthalpy import Carrier, Ledger, WATER, BLOOD, DELTA
from .thermometry import PROPERTIES, Tissue

_KW = wp.constant(wp.float64(PROPERTIES[Tissue.WATER].conductivity))
_KB = wp.constant(wp.float64(PROPERTIES[Tissue.BLOOD].conductivity))
_CW = wp.constant(wp.float64(WATER))
_ALPHA = wp.constant(wp.float64(DELTA))
# h = prefactor * sqrt(speed_mm_s), before the water half-cell floor.
_PR = (
    0.001
    * PROPERTIES[Tissue.WATER].heat_capacity
    / PROPERTIES[Tissue.WATER].conductivity
) ** (1 / 3)


def _coefficient(diameter_mm):
    length = diameter_mm * 0.001
    return (
        0.664
        * _PR
        * PROPERTIES[Tissue.WATER].conductivity
        * math.sqrt(1005.0 * length)
        / length
    )


@wp.kernel
def _assemble(
    kind: wp.array3d(dtype=int),
    label: wp.array3d(dtype=int),
    table: wp.array(dtype=wp.float64),
    concentration: wp.array3d(dtype=wp.float64),
    volume: wp.array3d(dtype=wp.float64),
    liquid: wp.array3d(dtype=wp.float64),
    shift: int,
    cube: wp.float64,
    temperature: wp.array3d(dtype=wp.float64),
    capacity: wp.array3d(dtype=wp.float64),
    conductivity: wp.array3d(dtype=wp.float64),
    fraction: wp.array3d(dtype=wp.float64),
    heating: int,
    error: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    code = label[i, j, k]
    w = k - shift
    wet = bool(False)
    if w >= 0:
        wet = kind[i, j, w] == FREE
    v = table[code]
    if code > 0:
        if wet:
            wp.atomic_max(error, 0, 1)
    elif wet:
        c = concentration[i, j, w]
        m = volume[i, j, w]
        if not (m >= wp.float64(0.5) and m <= wp.float64(1.5)):
            wp.atomic_max(error, 1, 1)
        v = _KW + (_KB - _KW) * c
        temperature[i, j, k] = liquid[i, j, w]
        capacity[i, j, k] = cube * _CW * m * (wp.float64(1.0) + _ALPHA * c)
    else:
        capacity[i, j, k] = wp.float64(0.0)
        if heating != 0 and fraction[i, j, k] > wp.float64(0.0):
            wp.atomic_max(error, 2, 1)
    conductivity[i, j, k] = v


@wp.func
def _film(
    face: wp.array3d(dtype=wp.vec3),
    p: wp.vec3i,
    d: int,
    length: wp.float64,
    coeff: wp.float64,
):
    # Tangential components at the liquid centre, not the wall-normal flux.
    val = wp.float64(0.0)
    for j in range(3):
        if j != d:
            q = wp.vec3i(p)
            q[j] -= 1
            u = wp.float64(0.5) * (
                wp.float64(face[q[0], q[1], q[2]][j])
                + wp.float64(face[p[0], p[1], p[2]][j])
            )
            val += u * u
    # Return a conductivity equivalent to h over a liquid half-cell.
    return wp.max(_KW, wp.float64(0.5) * length * coeff * wp.sqrt(wp.sqrt(val)))


@wp.kernel
def _join(
    label: wp.array3d(dtype=int),
    conductivity: wp.array3d(dtype=wp.float64),
    speed: wp.array3d(dtype=wp.vec3),
    length: wp.float64,
    coeff: wp.float64,
    shift: int,
    cover: wp.array3d(dtype=wp.float64),
    face: wp.array3d(dtype=wp.vec3d),
):
    i, j, k = wp.tid()
    p = wp.vec3i(i, j, k)
    link = wp.vec3d(wp.float64(0.0))
    if conductivity[i, j, k] > wp.float64(0.0):
        for d in range(3):
            if p[d] + 1 < label.shape[d]:
                q = wp.vec3i(p)
                q[d] += 1
                a = conductivity[i, j, k]
                b = conductivity[q[0], q[1], q[2]]
                if b > wp.float64(0.0):
                    here_liquid = label[i, j, k] == 0
                    there_liquid = label[q[0], q[1], q[2]] == 0
                    if here_liquid and not there_liquid:
                        a = _film(speed, wp.vec3i(i, j, k - shift), d, length, coeff)
                    if there_liquid and not here_liquid:
                        b = _film(
                            speed, wp.vec3i(q[0], q[1], q[2] - shift), d, length, coeff
                        )
                    link[d] = wp.float64(2.0) * length * a * b / (a + b)
                    if d == 2 and not here_liquid and there_liquid:
                        link[d] *= wp.float64(1.0) - cover[i, j, k]
    face[i, j, k] = link


@wp.kernel
def _return(
    kind: wp.array3d(dtype=int),
    temperature: wp.array3d(dtype=wp.float64),
    shift: int,
    base: wp.float64,
    liquid: wp.array3d(dtype=wp.float64),
    error: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    if kind[i, j, k] == FREE:
        temp = temperature[i, j, k + shift]
        if not (base - wp.float64(1.0e-8) <= temp and temp <= wp.float64(100.0)):
            wp.atomic_max(error, 3, 1)
        liquid[i, j, k] = temp


@dataclass(frozen=True, slots=True)
class Budget:
    fluid: Ledger
    tissue_j: float
    saline_j: float
    solid_delta_j: float
    solid_vapor_j: float
    liquid_vapor_j: float

    @property
    def residual_j(self):
        return math.fsum(
            (
                self.fluid.residual_j,
                self.tissue_j,
                self.saline_j,
                -self.solid_delta_j,
                -self.solid_vapor_j,
                -self.liquid_vapor_j,
            )
        )

    @property
    def relative(self):
        return abs(self.residual_j) / max(
            self.fluid.initial_j
            + self.fluid.released_j
            + self.tissue_j
            + self.saline_j,
            abs(self.solid_delta_j),
            self.fluid.liquid_j + self.fluid.storage_j + self.fluid.exported_j,
            self.solid_vapor_j + self.liquid_vapor_j,
            1.0e-15,
        )


class Exchange:
    """Conservative operator split. Call after Carrier.advance on the same clock."""

    def __init__(self, carrier: Carrier, labels, *, initial_c=37.0, diameter_mm):
        f = carrier.water
        a = np.asarray(labels)
        if (
            carrier.heat is None
            or a.ndim != 3
            or a.dtype.kind not in "iu"
            or a.shape[:2] != f.box.shape[:2]
            or a.shape[2] < f.box.shape[2]
            or np.any((a < 0) | (a == Tissue.BLOOD) | (a >= len(Tissue)))
            or np.any(a[:, :, -f.box.shape[2] :] == Tissue.WATER)
            or not np.any(a)
            or not math.isfinite(diameter_mm)
            or diameter_mm <= 0.0
            or np.any(np.asarray(initial_c) < carrier.heat.base)
        ):
            raise ValueError("Invalid solid, liquid or contact size")
        self.pad = a.shape[2] - f.box.shape[2]
        if np.any((a[:, :, self.pad :] != 0) & (f.kind.numpy() == FREE)):
            raise ValueError("Solid volume in active liquid")
        self.coefficient = _coefficient(diameter_mm)
        self.labels = a.copy()
        self.labels.flags.writeable = False
        self.carrier = carrier
        self.field = q = Field(self.labels, f.box.pitch, initial_c, device=f.device)
        self.conductivity = wp.zeros_like(q.capacity)
        self.contact = wp.zeros_like(q.capacity)
        conduct = [0.0] + [
            PROPERTIES[Tissue(i)].conductivity for i in range(1, len(Tissue))
        ]
        self.table = wp.array(np.array(conduct), dtype=wp.float64, device=f.device)
        self.errors = wp.zeros(4, dtype=int, device=f.device)
        self.fraction = None
        self.tissue_j = 0.0
        self.steps = 0
        length = q.dx * 0.001
        # For a film face the solid half-cell bounds the flux, even at
        # infinite h. The liquid inventory is required to be at least 1/2.
        minimum = min(
            0.5 * min(WATER, BLOOD), *(p.capacity_j_mm3_k for p in PROPERTIES.values())
        )
        worst = 12 * max(conduct) * length
        q.maximum_dt = min(q.maximum_dt, minimum * q.dx**3 / worst)

    def cover(self, mask):
        """Fraction of each upward solid face insulated by direct contact."""
        if mask is None:
            self.contact.zero_()
            return
        f = np.asarray(mask, float)
        if (
            f.shape != self.labels.shape
            or not np.all((0 <= f) & (f <= 1))
            or np.any((f > 0) & (self.labels < Tissue.VESSEL))
            or np.any(f[:, :, -1])
            or np.any((f[:, :, :-1] > 0) & (self.labels[:, :, 1:] != 0))
        ):
            raise ValueError("Invalid contact mask")
        self.contact.assign(np.ascontiguousarray(f))

    def source(self, tissue, liquid, fraction):
        f = self.carrier.water
        q = self.field
        a = np.asarray(tissue, float)
        b = np.asarray(liquid, float)
        if (
            a.shape != q.shape
            or b.shape != f.box.shape
            or not 0.0 <= fraction <= 1.0
            or not (np.isfinite(a.sum()) and np.isfinite(b.sum()))
            or np.any(a < 0)
            or np.any(b < 0)
            or np.any((a > 0) & (self.labels < Tissue.VESSEL))
            or np.any((b > 0) & (f.kind.numpy() != FREE))
            or (fraction > 0 and a.sum() <= 0)
            or (fraction < 1 and b.sum() <= 0)
        ):
            raise ValueError("Invalid heat source or phase allocation")
        dist = np.zeros(q.shape)
        if fraction > 0:
            dist[:] = a * (fraction / a.sum())
        if fraction < 1:
            dist[:, :, self.pad :] += b * ((1.0 - fraction) / b.sum())
        q.share.assign(dist)
        q.has_source = True
        self.fraction = fraction

    def advance(self, dt, power_w):
        b = self.carrier
        f = b.water
        q = self.field
        if (
            dt != f.last_dt
            or not 0 < dt <= q.maximum_dt
            or not math.isfinite(power_w)
            or power_w < 0.0
            or power_w
            and self.fraction is None
        ):
            raise ValueError("Invalid coupled heat step or unassigned current")
        f._launch(
            _assemble,
            f.kind,
            q.material,
            self.table,
            b.concentration,
            b.volume,
            b.heat.temperature,
            self.pad,
            wp.float64(q.dx**3),
            q.temperature,
            q.capacity,
            self.conductivity,
            q.share,
            int(power_w > 0),
            self.errors,
            shape=q.shape,
        )
        f._launch(
            _join,
            q.material,
            self.conductivity,
            f.face,
            wp.float64(0.001 * q.dx),
            wp.float64(self.coefficient),
            self.pad,
            self.contact,
            q.faces,
            shape=q.shape,
        )
        applied = self._exchange(dt, power_w)
        self.tissue_j += dt * applied * (self.fraction or 0.0)
        self.steps += 1
        return applied

    def _exchange(self, dt, power_w):
        q = self.field
        b = self.carrier
        f = b.water
        q.advance(dt, power_w)
        f._launch(
            _return,
            f.kind,
            q.temperature,
            self.pad,
            wp.float64(b.heat.base),
            b.heat.temperature,
            self.errors,
        )
        return power_w

    def report(self):
        errors = self.errors.numpy()
        if np.any(errors):
            raise RuntimeError(
                f"Invalid heat coupling (overlap, volume, lost source, range) {errors}"
            )
        q = self.field
        a = q.balance()
        vapor = q.vapor.numpy()
        b = Budget(
            self.carrier.energy(),
            self.tissue_j,
            a.input_j - self.tissue_j,
            a.stored_j,
            float(vapor[self.labels >= Tissue.VESSEL].sum()),
            float(vapor[self.labels < Tissue.VESSEL].sum()),
        )
        if not b.relative <= 1e-6:
            raise RuntimeError(f"Thermal ledger failed {b}")
        return b
