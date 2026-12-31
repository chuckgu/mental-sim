"""Reference policies for l4-laminotomy/3. They stop a bleed and make sure of it.

The endoscope stands still, and the mouth of a cut vein lies on the wall that it
does not see. What the robot does see is blood leaving the groove for the first
time. The burr has just come from there, and it fits the wall that it has cut.
So `Sealing` takes the first wax back along the way of the last second and a half.
The oozing wall needs wax as well, and a head full of it covers a third of that.
"""

from collections import deque
from dataclasses import replace

import cv2 as cv
import numpy as np

from drillbench.studio.laminotomy import PLAN, Motion, Report
from drillbench.studio.laminotomy_three import LOAD_S, OUTSIDE_MM, Command
from drillbench.studio.laminotomy_three import PLAN as LONGER

from .laminotomy_policy import ALONG, A, ASIDE, B, BESIDE, PEDESTAL, RELEASED_S, WITHIN
from .laminotomy_policy import Drained, Oracle, Script, _patch, _polygon

WAX_RULES = ("need", "wash")
# Bone beside the groove, where blood shows only once it has left the groove.
CORNERS = (-3.4, 4.4), (-3.4, -4.4), (3.4, -4.4), (3.4, 4.4)
BLOCK = _polygon([(*p, 0.0) for p in CORNERS])
OUTSIDE = BLOCK & ~_patch((-3.4, 3.4), 1.85, 0.0)
RISE, RED, PIXELS = 0.3, 0.5, 60  # of ln(R/G) within a second, its level, and how many
SPONGY_MM = (-2.2, -3.6)  # burr centre, two passes that reach all of the spongy bone
UP_MM = 5.6
LATE_S = LONGER.limit_s - 40.0  # no more wax after this, it could not be checked


def redness(image):
    light = np.maximum(image[..., :2].astype(np.float32) - PEDESTAL, 1.0)
    r, g = np.moveaxis(np.log(light), -1, 0)
    return cv.blur(r - g, (5, 5))


class Waxing(Script):
    """The moves with wax on the head, for whoever knows where it should go."""

    source = None  # burr centres along which the first wax goes, in the robot frame

    def around(self):
        """Along the whole groove and back, one pass above the other."""
        ends = [A, B]
        if self.source is not None:
            ends.sort(key=lambda p: np.linalg.norm(self.source[0][:2] - p))
        near, far = ends
        high, low = (self.surface + z for z in SPONGY_MM)
        path = (near, high), (near, low), (far, low), (far, high)
        return [np.array([*p, z]) for p, z in path]

    def wax(self, path):
        """Coat the head outside the portal, then follow the path along the wall."""
        high = max(self.surface + UP_MM, OUTSIDE_MM + 0.3)
        yield from self.reach((*map(float, ASIDE), high), 6.5, 0.0, "wax")
        yield from self.tube((*WITHIN, 1.3 - self.bottom))
        for _ in range(round(LOAD_S * 10)):
            yield Command(Motion(), self.water, "wax", wax=True)
        yield from self.tube(BESIDE)
        first, *rest = (tuple(map(float, p)) for p in path)
        yield from self.reach((*first[:2], high), 6.5, 0.0, "wax")
        yield from self.reach(first, 6.5, 0.0, "press the wax", patience=2.0)
        yield from self.hold(0.3, note="press the wax")
        for p in rest:
            yield from self.reach(p, 2.5, 0.0, "press the wax", patience=1.0)
        yield from self.hold(0.4, note="press the wax")
        x, y, _ = self.o.tip_mm
        yield from self.reach((x, y, high), 6.5, 0.0, "leave")
        yield from self.reach((*map(float, ASIDE), high), 6.5, 0.0, "leave")

    @staticmethod
    def until_opened(steps):
        """An older policy, up to the point where it would report the opening."""
        for command in steps:
            if isinstance(command, Report) and command.outcome == "opened":
                return
            yield command


class Sealing(Waxing, Drained):
    """Version 2's best policy, which then stops what bleeds and checks it."""

    def __init__(self, limits, without=(), *, remembers=True):
        super().__init__(set(without) - set(WAX_RULES), limits)
        self.on.update({rule: rule not in without for rule in WAX_RULES})
        self.remembers = remembers
        self.past = deque(maxlen=10)  # what the last second looked like
        self.path = deque(maxlen=16)  # and where the burr was

    def __call__(self, o):
        if self.remembers and self.source is None:
            self.notice(o)
        return super().__call__(o)

    def notice(self, o):
        """Blood on the bone beside the groove where there was none a second ago."""
        turning = o.arm[-1, 6] > 0.0
        red = redness(o.image)
        if turning and len(self.past) == self.past.maxlen:
            new = (red - np.median(np.stack(self.past), axis=0) > RISE) & (red > RED)
            if np.count_nonzero(new & OUTSIDE) > PIXELS:
                self.source = [np.array(p) for p in self.path]
        self.past.append(red)
        if turning:
            self.path.append(o.tip_mm)

    def bleeding(self):
        """From the picture alone. What bled before may be sealed by now."""
        self.bled = False
        return super().bleeding()

    def release(self):
        """Not before the wax. `watch` does it."""
        yield from ()

    def steps(self):
        yield from self.until_opened(super().steps())
        state = "bleeding"  # if it was seen, it came against the water pressure
        if self.source is not None:
            yield from self.wax(self.source)
        elif self.on["need"]:
            state = yield from self.watch()
        while state != "dry" and self.o.time_s < LATE_S:
            yield from self.wax(self.around())
            state = yield from self.watch()
        yield Report("opened", "ligament", state)

    def watch(self):
        """Wash the old blood out, shut every valve, and look for new blood."""
        if self.on["wash"]:
            yield from self.tube((*WITHIN, 1.3 - self.bottom))
            yield from self.hold(2.0, note="wash the old blood out")
            yield from self.tube(BESIDE)
        if not self.on["release"]:
            yield from self.hold(1.0, note="look")
            return self.bleeding()
        running = self.water
        self.water = replace(running, irrigation=False, valve=False)
        state = "unchecked"
        for k in range(round(RELEASED_S * 10)):
            yield from self.hold(0.1, note="release the pressure")
            state = self.bleeding()
            if k > 50 and state == "bleeding":
                break
        self.water = running
        return state


class Knowing(Waxing, Oracle):
    """Is told where the vein lies. Three heads of wax hold even the weakest film."""

    def mouth(self):
        """Burr centre at which the head covers the mouth of the vein."""
        y, z = self.case.vein_mm
        along = (y + PLAN.radius_mm * ALONG[0]) / ALONG[1]
        reach = np.linalg.norm(B - A) / 2
        return np.array([*(np.clip(along, -reach, reach) * ALONG), self.surface + z])

    def steps(self):
        yield from self.until_opened(super().steps())
        if self.case.lesion.vein:
            self.source = [self.mouth()]
            yield from self.wax(self.source * 3)
            for _ in range(2):
                yield from self.wax(self.around())
        yield Report("opened", "ligament", "dry")


def policies(limits):
    """Name to factory, as in laminotomy_study. Only the last is told the case."""
    from .laminotomy_policy import ByForce

    table = {
        "force": lambda case: ByForce(limits),
        "tells": lambda case: Drained((), limits),
        "careful": lambda case: Sealing(limits),
        "around": lambda case: Sealing(limits, remembers=False),
    }
    for rule in ("need", "wash", "release"):
        table[f"no_{rule}"] = lambda case, rule=rule: Sealing(limits, (rule,))
    table["oracle"] = Knowing
    return table
