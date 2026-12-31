"""The four existing motions with the clear lens as the only view of the floor."""

from drillbench.studio import dry
from drillbench.studio.laminotomy import Report
from . import dry_policy, laminotomy_laminae as shapes, laminotomy_sight as sight
from .laminotomy_riding import Watching

POLICIES = ("follow", "tilted", "wary", "peek")


class _Floor:
    """Limit Shaped and Peek to the same two measurements sent over JSON Lines."""

    seen = dry.Seen(0.0, None)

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
        yield from super().widen(deeper)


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
    def __init__(self, name, reading):
        if name not in POLICIES[1:]:
            raise ValueError("Unknown CT policy")
        self.floor = _Floor()
        self.inner = (
            Inspect(self.floor, reading)
            if name == "peek"
            else Along(self.floor, reading, name)
        )
        self.act = Watching(self.inner)

    def __call__(self, o):
        self.floor.seen = o.seen
        return super().__call__(o)


def policy(name, reading):
    if name == "follow":
        return dry_policy.Policy(name)
    return Guided(name, reading)
