"""Synthetic variation of the posterior L4 cap, channel and tissue gap."""

from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from ..coupled.sim import START, Case
from ..spine.anatomy import LO, STEP


@dataclass(frozen=True)
class Fixture:
    seed: int
    cap_mm: float
    proximity: float
    hardness: float
    stiffness: float
    channel_z: float
    channel_y: float
    inflow: float

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed <= 999999:
            raise ValueError("Invalid fixture number")
        Case(self.proximity, self.hardness, self.stiffness)
        for value, lo, hi in [
            (self.cap_mm, -0.85, 0.85),
            (self.channel_z, 27, 30),
            (self.channel_y, -9.0, -7.0),
            (self.inflow, 0.0, 1.5),
        ]:
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError("Fixture parameter outside test domain")

    @classmethod
    def draw(cls, seed):
        if type(seed) is not int or not 0 <= seed <= 999999:
            raise ValueError("Invalid seed")
        if seed == 0:
            return cls(0, 0.0, 1.0, 1.0, 1.0, 28.0, -26 / 3, 1.0)
        rng = np.random.default_rng(seed)

        def scalar(a, b):
            return round(float(rng.uniform(a, b)), 4)

        return cls(
            seed,
            scalar(-0.8, 0.8),
            scalar(0.0, 1.0),
            scalar(0.7, 1.4),
            scalar(0.6, 1.6),
            int(rng.integers(82, 90)) / 3,
            int(rng.choice([-26, -21])) / 3,
            scalar(0.75, 1.35),
        )

    @property
    def case(self):
        return Case(self.proximity, self.hardness, self.stiffness)

    def scene(self, base):
        # Compact support leaves all seams, deep anchors and the rigid atlas intact.
        scene = copy(base)
        a = scene.bone = copy(base.bone)
        x, y, z = np.ix_(*a.axes)

        def bump(v):
            q = np.clip(1.0 - v * v, 0, 1)
            return q * q

        width = bump((x - START[0]) / 2.55) * bump((y - START[1]) / 3.7)
        shift = self.cap_mm * width * bump((z - 35.45) / 4.1)
        if self.cap_mm:
            grid = np.indices(a.initial.shape, dtype=float)
            grid[2] -= shift / STEP
            a.initial = map_coordinates(a.initial, grid, order=1, mode="nearest")
        inside = a.initial >= 0.5
        a.goal = ((x - START[0]) ** 2 + (y - START[1]) ** 2 <= 1.25**2) & (z >= 27.0) & inside
        a.allowed = (z >= 26.5) & inside
        scene.goal = int(a.goal.sum())
        return scene

    def line(self):
        # Channel elements are aligned with cancellous test cells. Only occupied
        # elements can be breached. The reservoir itself is not an anatomic label.
        x = np.arange(-22, -7) / 3
        return np.column_stack(
            [x, np.full_like(x, self.channel_y), np.full_like(x, self.channel_z)]
        )


def cell(points):
    return np.rint((points - LO) / STEP).astype(int)
