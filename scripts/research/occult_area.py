"""Spatial endpoint on the public 10 Hz transmission frames only."""

from dataclasses import dataclass
import math

import numpy as np
from drillbench.studio.field_view import COUNTS, dark_fraction
from drillbench.studio.occult import finish

PRIMARY_S = 23.0
FINAL_S = 30.0
FRAMES = round((FINAL_S - PRIMARY_S) * 10) + 1
VALID = int(np.count_nonzero(COUNTS))


@dataclass(frozen=True, slots=True)
class AreaRule:
    """Rejected increase-only rule, retained solely for development comparisons."""

    threshold: float

    def __post_init__(self):
        if type(self.threshold) not in (float, int) or not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Expected a fraction of the field in [0, 1]")

    def decide(self, growth):
        if growth is None:
            return finish("unchecked")
        if not -1.0 <= growth <= 1.0:
            raise ValueError("Invalid signed change in obscuration")
        return finish("bleeding" if growth > self.threshold else "dry")


@dataclass(frozen=True, slots=True)
class Bounds:
    """Inclusive integer bin counts. One vote per frame, four votes required."""

    dry_max: int
    vein_min: int

    def __post_init__(self):
        if (
            type(self.dry_max) is not int
            or type(self.vein_min) is not int
            or not 0 <= self.dry_max < self.vein_min <= VALID
        ):
            raise ValueError("Expected two distinct, ordered development limits")

    def decide(self, counts):
        if len(counts) != 4:
            return finish("unchecked")
        if any(type(n) is not int or not 0 <= n <= VALID for n in counts):
            raise ValueError("Invalid field count")
        if max(counts) <= self.dry_max:
            return finish("dry")
        if min(counts) >= self.vein_min:
            return finish("bleeding")
        return finish("unchecked")


@dataclass(frozen=True, slots=True)
class Unresolved:
    """Overlapping development samples provide no usable spatial rule."""

    def decide(self, counts):
        return finish("unchecked")


class Occlusion:
    """The first frame precedes closure. All later frames must confirm closure."""

    def __init__(self, rule):
        if not isinstance(rule, (Bounds, Unresolved, AreaRule)):
            raise ValueError("An explicit development rule is required")
        self.rule = rule
        self.counts = []
        self.valid = True

    def update(self, o):
        i = len(self.counts)
        if (
            not math.isclose(o.time_s, PRIMARY_S + i / 10.0, abs_tol=1e-8, rel_tol=0)
            or i >= FRAMES
            or o.view is None
            or (i and (o.irrigation or o.valve))
        ):
            self.valid = False
            return
        # Subtract integer counts before dividing. A one-bin boundary must
        # not change its side because of two rounded fractional operands.
        self.counts.append(round(VALID * dark_fraction(o.view)))

    @property
    def growth(self):
        if self.valid and len(self.counts) == FRAMES:
            return (self.counts[-1] - self.counts[0]) / VALID
        return None

    def report(self):
        if isinstance(self.rule, AreaRule):
            return self.rule.decide(self.growth)
        if self.growth is None:
            return finish("unchecked")
        return self.rule.decide(self.counts[-4:])
