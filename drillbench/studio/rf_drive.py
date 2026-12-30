"""Current redistribution on a stationary bipolar contact."""

import math
import numpy as np

from .rf_domain import Refresh, warmed
from .rf_field import Conductor
from .rf_media import FAT_S_M, conductivity_map


class Drive:
    """One local conductor per contact. A new geometry starts a new solve.

    Temperature and blood refresh at 20 ms intervals during a pulse.
    Exhausting or replenishing any local water inventory bypasses the timer.
    """

    def __init__(self, geometry, pitch_mm, *, fat_s_m=FAT_S_M):
        self.geometry = geometry
        self.fat_s_m = fat_s_m
        self.electrical = Conductor(
            geometry.wet | (geometry.labels != 0), geometry.metal, pitch_mm
        )
        self.clock = Refresh()
        self.evaluations = 0
        self.events = 0
        self.max_error = 0.0
        self.time = -math.inf
        self.reset()

    def reset(self):
        self.clock.reset()
        self.solution = None
        self.dry = None

    def update(self, time_s, temp, dry, blood):
        if not math.isfinite(time_s) or time_s < self.time or time_s < 0:
            raise ValueError("Nonmonotone electrical clock")
        self.time = time_s
        changed = self.dry is not None and not np.array_equal(dry, self.dry)
        if self.clock.due(time_s, "on", changed):
            material = self.geometry.labels
            base = conductivity_map(
                material, self.geometry.wet, blood, fat_s_m=self.fat_s_m
            )
            sigma = warmed(material, base, temp, dry)
            self.solution = self.electrical.solve(sigma)
            self.dry = dry.copy()
            self.clock.record(time_s, "on")
            self.events += int(changed)
            self.evaluations += 1
            self.max_error = max(self.max_error, self.solution.error)
        return self.solution
