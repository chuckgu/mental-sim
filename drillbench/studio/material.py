"""Unresolved vertebral composition and CT layer priors for the M1 fixture."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi


# Assumed mineralised fraction in the reference cortical specimen. This is
# held fixed when varying fixture composition for a sensitivity analysis.
REFERENCE_CORTEX = 0.95


@dataclass(frozen=True, slots=True)
class Composition:
    trabecular: float = 0.133
    cortex: float = REFERENCE_CORTEX
    transition_mix: float = 0.5

    def __post_init__(self):
        if not (
            0 < self.trabecular < self.cortex <= 1 and 0 <= self.transition_mix <= 1
        ):
            raise ValueError("Invalid mineralised volume fraction")

    @property
    def mineral(self):
        t, c = self.trabecular, self.cortex
        return np.array((t, t + (c - t) * self.transition_mix, c))

    @property
    def work_scale(self):
        # Work per unit of *bulk* volume relative to the cortical coupon.
        return self.mineral / REFERENCE_CORTEX

    def separate(self, layers, bulk_mm3):
        solid = self.mineral[layers] * bulk_mm3
        return solid, bulk_mm3 - solid


@lru_cache(maxsize=12)
def material_map(b):
    """Layer surrogate from CT intensity rank and distance to the outer mask.

    The depth is evaluated on the complete 1 mm mask before the fixture crop.
    The two cues give a prior only. Sub-voxel laminae are unobservable.
    """
    inside = b.labels == 23
    depth = ndi.distance_transform_edt(inside)
    depth = ndi.map_coordinates(
        depth, (b.xyz + b.center).transpose(3, 0, 1, 2), order=1
    )
    depth = np.maximum(depth - 0.5, 0.0)
    hu = np.sort(b.hu[inside])
    rank = (
        np.searchsorted(hu, b.intensity, side="left")
        + np.searchsorted(hu, b.intensity, side="right")
    ) / (2.0 * len(hu))
    # One voxel of uncertainty also controls the prior decay length.
    score = 0.5 * (rank + np.exp(-depth))
    layers = np.digitize(score, [1 / 3, 2 / 3]).astype(np.uint8)
    for a in layers, depth:
        a.flags.writeable = False
    return layers, depth
