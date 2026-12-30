"""Prospective off-axis comparison. No fit or equilibrium code here."""

from dataclasses import dataclass
from itertools import product
from math import sqrt

# Local millimetres. Patches on the two sides have different axial stations.
OFFSETS = {"dura": 1.10, "nerve": 0.30, "ligament": 2.00, "muscle": 0.55}
DIRECTIONS = {
    "east": (1.0, 0.0, 0.0),
    "west": (-1.0, 0.0, 0.0),
    "along": (0.0, 1.0, 0.0),
    "back": (0.0, -1.0, 0.0),
    "out": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
    "oblique": (1.0 / sqrt(2), 0.0, -1.0 / sqrt(2)),
}
CENTRE = ("east", "west", "out", "down")
DEPTHS = (0.05, 0.10, 0.25, 0.50, 1.0, 2.0)
RADIUS_MM = 0.70
FORCE_FRACTION = 0.10
MOTION_MM = 0.10


@dataclass(frozen=True, slots=True)
class Path:
    tissue: str
    location: str
    direction: str

    @property
    def site_mm(self):
        dx = OFFSETS[self.tissue]
        return {
            "centre": (0.0, 0.0),
            "axial": (0.0, -1.5),
            "right": (dx, 1.25),
            "left": (-dx, 2.75),
        }[self.location]

    @property
    def unit(self):
        return DIRECTIONS[self.direction]


def paths():
    for t in OFFSETS:
        for p, d in product(("axial", "right", "left"), DIRECTIONS):
            yield Path(t, p, d)
        for d in CENTRE:
            yield Path(t, "centre", d)
