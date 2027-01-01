"""Four ways to decide whether an exposed ligament needs another pass.

Everything here is available to a policy. The groove is a nominal capsule, not
a scan of material left in the simulator. No input describes a true opening.
"""

import math

import numpy as np

from .laminotomy_laminae import ALONG, HALF_MM, RADIUS
from .laminotomy_sight import LENS

RULES = ("visible", "once", "estimate", "opposite")
LENGTH = 2 * (HALF_MM + RADIUS)
WIDTH = 2 * RADIUS

# Integrate a level pass over a fixed stencil of the *planned* swept ball.
# The centres run between -HALF_MM and +HALF_MM on the long axis s.
STEP = 0.025
S, U = np.meshgrid(
    np.arange(-LENGTH / 2 + STEP / 2, LENGTH / 2, STEP),
    np.arange(-RADIUS + STEP / 2, RADIUS, STEP),
)
RADIAL2 = U**2 + np.maximum(0, np.abs(S) - HALF_MM) ** 2
_INSIDE = RADIAL2 <= RADIUS**2
S, U = S[_INSIDE], U[_INSIDE]
LOSS = RADIUS - np.sqrt(RADIUS**2 - RADIAL2[_INSIDE])


def shadow(depth, lens):
    """Length obscured by the near wall of a groove of depth in mm."""
    eye = LENS[lens]
    distance = abs(float(eye[:2] @ ALONG)) - LENGTH / 2
    return min(LENGTH, max(0.0, depth * distance / float(eye[2])))


def estimate(visible, reading, lens, *, level_depth=None):
    """Approximate total open area from one nonempty view, in projected mm²."""
    if visible <= 0:
        return 0.0
    blind = shadow(reading.thickness_mm, lens)
    if level_depth is None:
        # With the passes tilted, assume uniform open area per unit length.
        if blind >= LENGTH:
            return visible
        return min(
            math.pi * RADIUS**2 + 2 * HALF_MM * WIDTH,
            visible * LENGTH / (LENGTH - blind),
        )
    # A level cut reaches the thin end first. Only add the hidden part that
    # the measured burr path would already have opened in the patient's CT.
    near = S if lens == "head" else -S
    hidden = near > LENGTH / 2 - blind
    along = math.tan(math.radians(reading.along_deg))
    across = math.tan(math.radians(reading.across_deg))
    thickness = reading.thickness_mm - S * along - U * across
    through = level_depth - LOSS >= thickness
    return visible + int(np.count_nonzero(hidden & through)) * STEP**2


def together(first, second, thickness_mm):
    """A conservative union. Deduct up to one rectangle of shared view.

    When both hidden lengths add up to more than the length of the groove
    a central band remains unobserved. Give it no credit.
    """
    overlap = max(
        0.0, LENGTH - shadow(thickness_mm, "head") - shadow(thickness_mm, "tail")
    )
    return first + second - min(first, second, overlap * WIDTH)
