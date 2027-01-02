"""What lies under the patch, and the blood that keeps the skin warm.

Without it the lowest cell of the patch is insulated, which is right for a second. A
treatment goes on for minutes, and each spray takes more heat from the skin than the light
brings. That heat comes back from below and with the blood.

Temperatures are kept as deviations from the skin at rest. At rest the air takes just what
the body sends, and nothing changes. So the air counts as being as warm as the skin, and
blood only evens out what differs from rest: it warms cold skin, and cools warm skin.
"""

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Body:
    """The lowest layer of the patch goes on down to `depth_mm`, insulated there."""

    depth_mm: float = 12.0
    growth: float = 1.6  # from one layer to the next
    # Share of the heat of a tissue that fresh blood replaces in a second. Skin of the
    # cheek at rest: 12.9 mL/min in 100 g. See docs/product/research/SKIN_COLD.md.
    flow_per_s: dict = field(default_factory=lambda: dict(dermis=0.0023, fat=0.0005))

    def __post_init__(self):
        if not (
            0 < self.depth_mm < math.inf
            and 1 <= self.growth < math.inf
            and all(0 <= v < math.inf for v in self.flow_per_s.values())
        ):
            raise ValueError("Invalid body below the patch")
