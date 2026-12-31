"""Finite water inventories coupled to conservative blood/saline advection.

The transported scalar is base + H/C. H includes the local liquid latent
inventory. Only the decoded temperature enters conduction and conductivity.
Stationary tissue loses moisture irreversibly. The moving phase is in local
thermal equilibrium and can condense as it mixes. No gas momentum is solved.
"""

from dataclasses import dataclass
import math

import numpy as np

from ..engine import wp
from .bioheat import _ABS, _E, _INV, _J, _N, _RATE, _transfer
from .enthalpy import Carrier, Heat, Ledger
from .heat_transfer import Exchange
from .rf_domain import reserve
from .thermometry import Tissue

_LW, _LB = (
    wp.constant(wp.float64(a))
    for a in reserve(np.array([Tissue.WATER, Tissue.BLOOD]), 1.0)
)
_SOLID = wp.constant(int(Tissue.VESSEL))


class TotalEnthalpy(Heat):
    """Advect energy in temperature units. Initial and inlet values stay physical."""

    maximum = np.finfo(np.float64).max


class Mixture(Carrier):
    heat_type = TotalEnthalpy


@wp.func
def _state(
    dry: wp.array3d(dtype=int),
    changed: wp.array(dtype=int),
    i: int,
    j: int,
    k: int,
    value: int,
):
    if dry[i, j, k] != value:
        dry[i, j, k] = value
        wp.atomic_max(changed, 0, 1)


@wp.kernel
def _decode(
    label: wp.array3d(dtype=int),
    heat: wp.array3d(dtype=wp.float64),
    cap: wp.array3d(dtype=wp.float64),
    blood: wp.array3d(dtype=wp.float64),
    volume: wp.array3d(dtype=wp.float64),
    shift: int,
    cube: wp.float64,
    limit: wp.array3d(dtype=wp.float64),
    latent: wp.array3d(dtype=wp.float64),
    dry: wp.array3d(dtype=int),
    changed: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    if label[i, j, k] != 0:
        return
    zero = wp.float64(0.0)
    c = cap[i, j, k]
    if c <= zero or k < shift:
        limit[i, j, k] = zero
        latent[i, j, k] = zero
        _state(dry, changed, i, j, k, 0)
        return
    q = k - shift
    available = cube * volume[i, j, q] * (_LW + (_LB - _LW) * blood[i, j, q])
    limit[i, j, k] = available
    t = heat[i, j, k]
    stored = wp.clamp((t - wp.float64(100.0)) * c, zero, available)
    latent[i, j, k] = stored
    heat[i, j, k] = t - stored / c
    _state(dry, changed, i, j, k, int(stored >= available))


@wp.kernel
def _partition(
    label: wp.array3d(dtype=int),
    old: wp.array3d(dtype=wp.float64),
    temperature: wp.array3d(dtype=wp.float64),
    cap: wp.array3d(dtype=wp.float64),
    above: wp.array3d(dtype=wp.float64),
    limit: wp.array3d(dtype=wp.float64),
    spent: wp.array3d(dtype=wp.float64),
    latent: wp.array3d(dtype=wp.float64),
    vaporized: wp.array3d(dtype=wp.float64),
    condensed: wp.array3d(dtype=wp.float64),
    dry: wp.array3d(dtype=int),
    changed: wp.array(dtype=int),
    shift: int,
    dt: wp.float64,
    active: int,
    base: wp.float64,
    scalar: wp.array3d(dtype=wp.float64),
    omega: wp.array3d(dtype=wp.float64),
    dose: wp.array3d(dtype=wp.float64),
    error: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    boil = wp.float64(100.0)
    c = cap[i, j, k]
    if c <= zero:
        return
    code = label[i, j, k]
    after = temperature[i, j, k]
    avail = limit[i, j, k]
    surplus = above[i, j, k]
    if code == 0:
        # The predictor advanced only sensible energy. Put back the latent
        # inventory decoded before conduction, including any excess above boiling.
        before = latent[i, j, k]
        h = before + surplus
        scalar[i, j, k - shift] = after + h / c
        used = wp.clamp(h + (after - boil) * c, zero, avail)
        after += (h - used) / c
        latent[i, j, k] = used
        vaporized[i, j, k] += wp.max(zero, used - before)
        condensed[i, j, k] += wp.max(zero, before - used)
    else:
        before = spent[i, j, k]
        used = wp.min(avail, before + surplus)
        after += (surplus - (used - before)) / c
        spent[i, j, k] = used
        if code >= _SOLID and active != 0:
            mean = wp.min(boil, wp.float64(0.5) * (old[i, j, k] + after))
            inv = one / (_ABS + mean)
            omega[i, j, k] += dt * wp.exp(_J - _E * inv)
            dose[i, j, k] += dt * _RATE * wp.exp(_N * (_INV - inv))
    _state(dry, changed, i, j, k, int(used >= avail))
    if not (after >= base - wp.float64(1e-8) and wp.isfinite(after)):
        wp.atomic_max(error, 3, 1)
    temperature[i, j, k] = after


@dataclass(frozen=True, slots=True)
class Energy:
    """Liquid gross phase changes are diagnostics, already in advected energy."""

    fluid: Ledger
    tissue_j: float
    saline_j: float
    solid_delta_j: float
    solid_vapor_j: float
    backing_vapor_j: float
    liquid_vapor_j: float
    liquid_condensed_j: float
    liquid_latent_j: float
    csf_j: float

    @property
    def residual_j(self):
        return math.fsum(
            (
                self.fluid.residual_j,
                self.tissue_j,
                self.saline_j,
                self.csf_j,
                -self.solid_delta_j,
                -self.solid_vapor_j,
                -self.backing_vapor_j,
            )
        )

    @property
    def relative(self):
        return abs(self.residual_j) / max(
            self.fluid.initial_j
            + self.fluid.released_j
            + self.tissue_j
            + self.saline_j
            + self.csf_j,
            abs(self.solid_delta_j),
            self.fluid.liquid_j + self.fluid.storage_j + self.fluid.exported_j,
            1.0e-15,
        )


class PhaseExchange(Exchange):
    """Thermal faces and pressure fluxes are inherited unchanged."""

    def __init__(self, carrier, labels, **kwargs):
        if not isinstance(carrier.heat, TotalEnthalpy):
            raise TypeError("RF requires transport of total enthalpy")
        super().__init__(carrier, labels, **kwargs)
        q = self.field
        self.csf_j = 0.0
        self.limit = wp.array(
            reserve(self.labels, q.dx), dtype=wp.float64, device=q.device
        )
        self.dry = wp.zeros_like(q.material)
        self.changed = wp.zeros(1, dtype=int, device=q.device)
        self.latent = wp.zeros_like(q.vapor)
        self.vaporized = wp.zeros_like(q.vapor)
        self.condensed = wp.zeros_like(q.vapor)
        self.above = wp.empty_like(q.vapor)

    def _excite(self, power_w):
        """An electrical drive can now read the decoded local state."""

    def _delivered(self, watts):
        return watts

    def _gather(self):
        """A deformed surface can transfer heat to reference parcels here."""

    def _exchange(self, dt, power_w):
        q = self.field
        b = self.carrier
        f = b.water
        f._launch(
            _decode,
            q.material,
            q.temperature,
            q.capacity,
            b.concentration,
            b.volume,
            self.pad,
            wp.float64(q.dx**3),
            self.limit,
            self.latent,
            self.dry,
            self.changed,
            shape=q.shape,
        )
        self._excite(power_w)
        power_w = self._delivered(power_w)
        self.above.zero_()
        # Use the same face stencil as the original solid assay. Delay
        # evaporation and dose until the remaining water is known.
        f._launch(
            _transfer,
            q.temperature,
            q.capacity,
            q.faces,
            q.wall,
            q.share,
            q.material,
            wp.float64(dt),
            wp.float64(power_w),
            wp.float64(25.0),
            0,
            q.second,
            q.omega,
            q.dose,
            self.above,
            q.external,
            shape=q.shape,
        )
        self._gather()
        q.input_j += power_w * dt
        f._launch(
            _partition,
            q.material,
            q.temperature,
            q.second,
            q.capacity,
            self.above,
            self.limit,
            q.vapor,
            self.latent,
            self.vaporized,
            self.condensed,
            self.dry,
            self.changed,
            self.pad,
            wp.float64(dt),
            int(q.input_j > 0.0),
            wp.float64(b.heat.base),
            b.heat.temperature,
            q.omega,
            q.dose,
            self.errors,
            shape=q.shape,
        )
        q.temperature, q.second = q.second, q.temperature
        return power_w

    def report(self):
        error = self.errors.numpy()
        if np.any(error):
            raise RuntimeError(
                f"RF coupling failed (overlap, volume, lost source, range) {error}"
            )
        q = self.field
        a = q.balance()
        spent = q.vapor.numpy()
        latent = self.latent.numpy()
        if not np.all(
            (spent >= 0) & (latent >= 0) & (spent + latent <= self.limit.numpy())
        ):
            raise FloatingPointError("Local water inventory exceeded")
        r = Energy(
            self.carrier.energy(),
            self.tissue_j,
            a.input_j - self.tissue_j - self.csf_j,
            a.stored_j,
            float(spent[self.labels >= Tissue.VESSEL].sum()),
            float(spent[self.labels == Tissue.WATER].sum()),
            float(self.vaporized.numpy().sum()),
            float(self.condensed.numpy().sum()),
            float(latent.sum()),
            self.csf_j,
        )
        if not r.relative <= 1e-6:
            raise RuntimeError(f"RF heat ledger failed {r}")
        return r
