"""Reduced channel model in a deformable surgical test fixture.

All thermal, dose and fluid units are arbitrary. This is a simulation stress
test without clinical thresholds or device settings.
"""

import numpy as np
from scipy.ndimage import laplace

from ..scope.flow import Transport
from ..spine.anatomy import RADIUS, SHAPE, STEP
from .fixture import cell

ORIGIN = np.array([-9.0, -11.0, 21.0])
SIZE = (22, 22, 34)
GRID = np.moveaxis(np.indices(SIZE), 0, -1) * STEP + ORIGIN
D = 0.46
SUPPLY = 88.0


class Channel:
    def __init__(self, spec, stock):
        self.line = spec.line()
        idx = cell(self.line)
        self.cells = np.ravel_multi_index(idx.T, SHAPE)
        self.connected = stock.field.ravel()[self.cells] >= 0.5
        if not self.connected.any():
            raise ValueError("No connected channel")
        self.inflow = spec.inflow
        self.indices = tuple(np.rint((self.line - ORIGIN) / STEP).astype(int).T)
        self.temp = np.zeros(SIZE)
        self.dose = np.zeros(SIZE)
        self.broken = np.zeros(len(idx), bool)
        self.flow = Transport(seed=spec.seed + 31, dye=False)
        self.pulse_time = 0.0
        self.rejected_time = 0.0
        self.peak = 0.0
        self.opened = None
        self.rate = 0.0
        self.remaining = SUPPLY
        self.applied = False

    @property
    def seal(self):
        return np.clip(self.dose[self.indices] / 0.32, 0.0, 1.0)

    @property
    def open_fraction(self):
        if not self.broken.any():
            return 0.0
        return float((1.0 - self.seal[self.broken]).mean())

    def step(self, now, removed_ids, removed_xyz, tip, rotor, wash, request):
        dt = now - self.flow.t
        if not 0 < dt <= 0.021:
            raise ValueError("Transport timestep")
        self.flow.step(now, removed_xyz, rotor, wash)
        active = self.broken.copy()
        if len(removed_ids):
            self.broken |= self.connected & np.isin(self.cells, removed_ids)
            if self.opened is None and self.broken.any():
                self.opened = now
        # Interlock the fictional coaxial heating element with rotor inertia.
        self.applied = request and rotor < 0.05
        if request and not self.applied:
            self.rejected_time += dt
        if self.applied:
            self.pulse_time += dt
        if self.applied or self.peak:
            # Explicit 6-neighbour stencil. Outside the grid: no flux.
            # At maximum dt the diffusion number is <1/6.
            t = self.temp
            t += dt * (D / STEP**2 * laplace(t, mode="nearest") - (0.92 + 1.24 * wash) * t)
            if self.applied:
                r = np.linalg.norm(GRID - tip, axis=-1)
                t += dt * 4.8 * np.exp(-0.5 * ((r - RADIUS) / 0.55) ** 2)
            self.dose += dt * np.maximum(0, t - 0.24)
            self.peak = max(self.peak, float(t.max()))
        # A cell opens at the end of a completed interval. Emission starts in
        # the next interval. Only deposition, never dilution, seals the channel.
        area = active * (1.0 - self.seal)
        capacity = float(area.sum())
        mass = min(self.remaining, dt * 19.0 * self.inflow * (1.0 - np.exp(-0.6 * capacity)))
        if mass > 0:
            rng = self.flow.rng
            where = rng.choice(len(self.line), 12, p=area / capacity)
            self.flow._emit(self.line[where] + rng.normal(0, 0.07, (12, 3)), mass, 1)
            self.remaining -= mass
        self.rate = mass / dt
