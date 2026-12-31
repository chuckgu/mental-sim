"""Electrical source for a moving, perfused window.

The command requests watts. A peak-voltage ceiling bounds delivery, then
interface currents determine which
fraction of each interval heats saline, stationary CSF and each tissue.
"""

import math
from time import perf_counter

import numpy as np

from .current import FREE
from .rf_collar import Folding
from .rf_contact import Projection
from .rf_fast import NativeDrive
from .rf_media import FAT_S_M, Tissue


PEAK_V = 190.0


def delivered(watts, ohm):
    """Sinusoidal generator, resistive load and no arcs. No solve while off."""
    if not math.isfinite(watts) or watts < 0:
        raise ValueError("Invalid power request")
    if watts == 0:
        return 0.0
    if ohm is None or not 0.0 < ohm < math.inf:
        raise ValueError("Powered contact requires a finite positive impedance")
    return min(watts, PEAK_V**2 / (2 * ohm))


class Electrical(Folding):
    drive_type = NativeDrive

    def __init__(self, *args, factor, fat_s_m=FAT_S_M, **kwargs):
        if (
            type(factor) is not int
            or factor < 1
            or not math.isfinite(fat_s_m)
            or fat_s_m <= 0
        ):
            raise ValueError("Invalid electrical grid or adipose conductivity")
        super().__init__(*args, **kwargs)
        self.factor = factor
        self.fat_s_m = fat_s_m
        self.projection = self.drive = None
        self.at_s = 0.0
        self.wall_s = 0.0
        self.evaluations = self.events = self.pulses = 0
        self.error = self.max_shift_mm = self.peak_rerouted = 0.0
        self.last_ohm = self.first = None
        self.by_material = np.zeros(len(Tissue))
        self.portions = np.zeros_like(self.by_material)
        self.on = False
        self.history = []
        self.request_w = self.raw_error = 0.0

    def attach(self, patch):
        super().attach(patch)
        self.projection = self.drive = None
        if patch is not None:
            # A valid stationary geometry, not a prescribed tissue ratio.
            self.fraction = 0.0
        self.changed.zero_()

    def source(self, *_args, **_kwargs):
        raise ValueError(
            "Electrical sources require total power and a stationary contact"
        )

    def _begin(self):
        patch = self.patch
        b = self.carrier
        self.projection = p = Projection(
            patch, b.water.kind.numpy() == FREE, self.factor
        )
        self.drive = self.drive_type(p.geometry, p.pitch_mm, fat_s_m=self.fat_s_m)
        self.max_shift_mm = max(self.max_shift_mm, p.maximum_shift_mm)

    def _solve(self):
        start = perf_counter()
        if self.projection is None:
            self._begin()
        p = self.projection
        d = self.drive
        q = self.field
        dry = p.sample(self.dry.numpy()).astype(bool)
        self.changed.zero_()
        if not d.clock.due(self.at_s, "on", not np.array_equal(dry, d.dry)):
            return
        c = self.carrier.concentration.numpy()
        if not (c.min() >= -1e-9 and c.max() <= 1 + 1e-9):
            raise FloatingPointError("Invalid blood composition in RF solve")
        blood = np.pad(c, ((0, 0), (0, 0), (self.pad, 0)))
        events = d.events
        if isinstance(d, NativeDrive):
            d.electrical.set_power_reference(self.request_w, PEAK_V)
        status = d.update(
            self.at_s,
            p.sample(q.temperature.numpy()),
            dry,
            np.clip(p.sample(blood), 0.0, 1.0),
        )
        a = status.fractions
        dist = p.sum_watts(a)
        if abs(dist.sum() - 1.0) > 1.0e-10:
            raise ArithmeticError("Electrical projection changed the total power")
        self.portions = np.bincount(
            p.geometry.labels.ravel(), a.ravel(), minlength=len(Tissue)
        )
        self.fraction = float(self.portions[int(Tissue.VESSEL) :].sum())
        self.peak_rerouted = max(self.peak_rerouted, float(a[p.fringe].sum()))
        q.share.assign(dist)
        q.has_source = True
        self.error = max(self.error, status.error)
        self.last_ohm = status.impedance_ohm
        self.raw_error = max(
            self.raw_error, getattr(d.electrical, "raw_error", status.error)
        )
        self.events += d.events - events
        self.evaluations += 1
        if self.first is None:
            self.first = self.fraction
        self.history.append(
            (self.at_s, self.fraction, self.last_ohm, d.events != events)
        )
        self.wall_s += perf_counter() - start

    def _excite(self, power_w):
        super()._excite(power_w)
        if power_w:
            d = self.drive
            if self.on and self.request_w != power_w and d is not None:
                # Reducing the command can require a stricter current solve.
                d.clock.reset()
            self.request_w = power_w
            if (
                d is None
                or d.clock.due(self.at_s, "on", False)
                or self.changed.numpy()[0]
            ):
                self._solve()
            self.pulses += int(not self.on)
            self.on = True
        else:
            if self.on and self.drive is not None:
                self.drive.reset()
            self.on = False

    def _delivered(self, watts):
        return delivered(watts, self.last_ohm)

    def advance(self, dt, power_w):
        power_w = super().advance(dt, power_w)
        self.at_s += dt
        if power_w > 0:
            self.by_material += dt * power_w * self.portions
            self.csf_j = float(self.by_material[Tissue.WATER])

    def audit(self):
        z = self.by_material
        total = self.field.input_j
        if max(
            abs(float(z.sum()) - total),
            abs(self.tissue_j - float(z[Tissue.VESSEL :].sum())),
        ) > 1e-9 * max(total, 1.0):
            raise ArithmeticError("Power allocation drift")
        return dict(
            evaluations=self.evaluations,
            current_relative_error=self.raw_error,
            events=self.events,
            pulses=self.pulses,
            electrical_pitch_mm=self.field.dx / self.factor,
            first_tissue_fraction=self.first,
            mean_tissue_fraction=self.tissue_j / total if total else None,
            last_ohm=self.last_ohm,
            error=self.error,
            fringe_fraction=self.peak_rerouted,
            max_shift_mm=self.max_shift_mm,
            saline_j=float(z[Tissue.VOID]),
            csf_j=self.csf_j,
            nerve_j=float(z[Tissue.NERVE]),
            vessel_j=float(z[Tissue.VESSEL]),
            fat_j=float(z[Tissue.FAT]),
            ligament_j=float(z[Tissue.LIGAMENT]),
            bone_j=float(z[Tissue.CORTICAL] + z[Tissue.CANCELLOUS]),
            dura_j=float(z[Tissue.DURA]),
        )
