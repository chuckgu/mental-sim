"""Local research model of optical deposition and subsequent heating.

Construct a Patch (mm, positive z into the tissue), then keep one Laser
per patch. fire() advances through emission, wait() advances in seconds.
damage(), picture() and cut() observe that state without advancing time.
refill() replaces blood in segments selected by the caller. Treat
a nonempty outside_phase mask as a limit of the thermal model.

For units, experiments and unresolved comparisons see
docs/product/research/SKIN_LIGHT.md and SKIN_VALIDATION.md.
"""

from .bubbles import Bubbles
from .heat import Boundary
from .laser import Laser, Pulse, Resolution
from .materials import HeatShock, Kinetics, Thermal
from .patch import Layer, Patch, Vessel
from .photons import Beam, Optical
from .spray import Spray
from .section import Cut, Section

__all__ = [
    "Beam",
    "Bubbles",
    "Cut",
    "Boundary",
    "HeatShock",
    "Kinetics",
    "Laser",
    "Layer",
    "Optical",
    "Patch",
    "Pulse",
    "Resolution",
    "Spray",
    "Section",
    "Thermal",
    "Vessel",
]
