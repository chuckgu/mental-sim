"""Motion of the exchangeable probe in the prepared, synthetic guide."""

import math
from types import MappingProxyType
import numpy as np

from .ligament import Contact, SITE_Z
from .current import Chamber
from .window import Access, SPAN, PARK_Z, MAX_SPEED, check_position

PROBE_Y = -1.38
PROBE_Z = SITE_Z + 0.82


def programme(incise, dt, *, hold_s=1.0):
    """Straight segments in the certified through corridor, with exchange above the block."""
    local = "blade" if incise else "sham"
    here = (0.0, -SPAN, PARK_Z)
    for mode, label, y, z, duration in (
        (local, "approach", -SPAN, SITE_Z, 0.85),
        (local, "traverse", SPAN, SITE_Z, 0.55),
        (local, "withdraw", SPAN, PARK_Z, 0.85),
        ("probe", "exchange", PROBE_Y, PARK_Z, 0.5),
        ("probe", "lower", PROBE_Y, PROBE_Z, 0.75),
        ("probe", "contact", PROBE_Y, PROBE_Z, hold_s),
        ("probe", "lift", PROBE_Y, PARK_Z, 0.75),
        ("probe", "inspect", PROBE_Y, PARK_Z, 0.5),
    ):
        end = (0.0, y, z)
        n = round(duration / dt)
        if n <= 0 or not math.isclose(n * dt, duration, abs_tol=1e-12):
            raise ValueError("Segment does not fit the clock")
        for j in range(1, n + 1):
            pos = (
                end
                if j == n
                else tuple(u + (v - u) * (j / n) for u, v in zip(here, end))
            )
            yield label, Contact(pos, mode), j == n
        here = end


CLEARANCE_Z = PROBE_Z + 2.0
TARGETS = MappingProxyType(
    {
        "first": Contact((0.0, PROBE_Y, PROBE_Z), "probe"),
        "second": Contact((0.0, -PROBE_Y, PROBE_Z), "probe"),
    }
)


def station(tip):
    if tip.mode != "probe":
        raise ValueError("Bipolar tip required")
    if tip.tip_mm[2] == PARK_Z:
        return "lift"
    for k, t in TARGETS.items():
        if tip == t:
            return k
    return "moving"


def guide(previous, goal, dt):
    """Rise before lateral travel. Do not hide a move inside an action change."""
    check_position(previous)
    if (
        previous.mode != "probe"
        or not 0.0 < dt <= 0.001
        or (goal != "lift" and goal not in TARGETS)
    ):
        raise ValueError("Invalid target, clock or instrument")
    x, y, z = previous.tip_mm
    if x != 0.0:
        raise ValueError("Off centre in the instrument guide")
    if station(previous) == goal:
        return previous
    if goal == "lift":
        axis, end = 2, PARK_Z
    elif (yp := TARGETS[goal].tip_mm[1]) == y:
        axis, end = 2, PROBE_Z
    elif z < CLEARANCE_Z:
        axis, end = 2, CLEARANCE_Z
    else:
        axis, end = 1, yp
    pos = list(previous.tip_mm)
    delta = end - pos[axis]
    d = dt * MAX_SPEED
    pos[axis] = end if abs(delta) <= d + 1e-12 else pos[axis] + math.copysign(d, delta)
    return Contact(tuple(pos), "probe")


def refine(access):
    """Divide each M1 cell into eight children, leaving the aperture unchanged."""
    if access.box.pitch != 1 / 3:
        raise ValueError("Expected the 1/3 mm preparation")
    cells = access.stock[1:-1, 1:-1, 1:-1]
    if np.count_nonzero(cells) != np.count_nonzero(access.stock):
        raise ValueError("Occupied ghost cells")
    inside = cells.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    return Access(Chamber(1 / 6), np.pad(inside, 1), dict(access.report))
