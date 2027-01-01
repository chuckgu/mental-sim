"""The four existing motions with the clear lens as the only view of the floor."""

import math

import numpy as np

from drillbench.studio import dry, dry_lamina as ct
from drillbench.studio.laminotomy import PLAN, TURNING_RPM, Report
from . import dry_opening as opening
from . import dry_policy, laminotomy_laminae as shapes, laminotomy_sight as sight
from .laminotomy_riding import Watching

POLICIES = ("follow", "tilted", "wary", "peek")


class _Floor:
    """Limit Shaped and Peek to the same two measurements sent over JSON Lines."""

    def __init__(self, name, reading, rule, lens):
        self.name, self.reading, self.rule, self.lens = name, reading, rule, lens
        self.seen = dry.Seen(0.0, None)
        self.low = math.inf
        self.move = None

    def observe(self, o):
        self.seen = o.seen
        turning = o.arm[:, 6] > TURNING_RPM
        if turning.any():
            # As in Riding.relative, remove only the height read by the tracker.
            z = o.arm[turning, 2] - o.arm[turning, 8]
            self.low = min(self.low, float(np.min(z)))

    def estimate(self, surface):
        depth = surface + PLAN.radius_mm - self.low if self.name == "peek" else None
        return opening.estimate(
            self.seen.area_mm2, self.reading, self.lens, level_depth=depth
        )

    @property
    def opened_mm2(self):
        # Wait for identification even at exactly 0.2 mm².
        return self.seen.area_mm2 if self.seen.tissue is not None else 0.0

    def __call__(self, tool=True):
        # A withdrawn tool can still block some rays. Never remove it digitally.
        return self.opened_mm2

    def reach_mm(self):
        # The research controller logs depth at the first look. It has no
        # such sensor in practice and never branches on that number.
        return None


class _Report:
    def steps(self):
        try:
            yield from super().steps()
        except ValueError as error:
            if str(error) not in ("The resistance never fell", "Never saw a hole"):
                raise
            yield Report("handoff", "unknown")
            return
        yield Report("opened", "ligament")

    def widen(self, deeper):
        # The reference surface study had no tissue to identify. In practice,
        # keep the v4 decision before any motion that would widen the opening.
        if self.bone.seen.tissue == "dura":
            yield Report("handoff", "dura")
            return
        floor = self.bone
        # Every motion through the first opening and the 0.6 mm pass is the
        # same. Shaped asks for another pass only if the view is still small.
        if getattr(self, "widened", False):
            area = floor.seen.area_mm2
            if floor.rule == "once":
                yield Report("opened", "ligament")
                return
            if floor.rule == "estimate":
                area = floor.estimate(self.surface)
            if floor.rule == "opposite":
                floor.lens = "head" if floor.lens == "tail" else "tail"
                floor.move = ct.MoveLens(floor.lens)
                yield self.order(None, 0.0, 0.0, "opposite view")
                area = opening.together(area, floor.seen.area_mm2, self.thick)
            if area >= PLAN.need_mm2:
                yield Report("opened", "ligament")
                return
        yield from super().widen(deeper)
        self.widened = True


class Along(_Report, shapes.Shaped):
    pass


class Inspect(_Report, sight.Peek):
    def __init__(self, view, reading):
        # Peek normally constructs a lens from the actual specimen. The
        # practice version can only use sight measurements in observations.
        shapes.Shaped.__init__(self, view, reading, "level")
        self.fills = True
        self.lens = view
        self.see_mm2 = dry.IDENTIFY_MM2
        self.looks = 0


class Guided(dry_policy.Policy):
    def __init__(self, name, reading, *, rule, lens):
        if name not in POLICIES[1:]:
            raise ValueError("Unknown CT policy")
        if lens not in ct.LENSES or rule not in opening.RULES:
            raise ValueError("Unknown view or area rule")
        self.floor = _Floor(name, reading, rule, lens)
        self.inner = (
            Inspect(self.floor, reading)
            if name == "peek"
            else Along(self.floor, reading, name)
        )
        self.act = Watching(self.inner)

    def __call__(self, o):
        self.floor.observe(o)
        action = super().__call__(o)
        if self.floor.move is not None:
            action, self.floor.move = self.floor.move, None
        return action


def policy(name, reading, *, rule=None, lens="tail"):
    if rule is not None and name not in ("wary", "peek"):
        raise ValueError("Only wary and peek can repeat a widening pass")
    if name == "follow":
        return dry_policy.Policy(name)
    return Guided(name, reading, rule=rule or "visible", lens=lens)
