"""Isolate wall displacement on the accepted indentation and lateral-travel paths."""

from .flex_study import design, PENALTY

CENTRE = (0.5, 0.5)
SIDE_MM = 3.0
BOTTOM_MM, TOP_MM = -8.0, -5.0
DYE_BELOW_MM = -5.5


def pairs():
    # Same mechanical trajectory, same initial fluid, two grids.
    for c in design():
        if c.n == 8 and c.penalty == PENALTY:
            yield c, (3, 6)
