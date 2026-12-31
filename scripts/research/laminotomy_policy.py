"""Reference policies for l4-laminotomy. They receive what every participant does.

`Careful` follows the six instructions in `directives.py`. Each can be left
out to see what it is worth. The others leave out more, and one is told the
hidden case.
"""

from dataclasses import dataclass, replace
import math

import cv2 as cv
import numpy as np

from drillbench.scope.material import CAM
from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.current import SHAFT
from drillbench.studio.directives import DIRECTIVES
from drillbench.studio.eye import WIDTH, inside, pixel
from drillbench.studio.lamina import TOP
from drillbench.studio.laminotomy import PLAN, TASK, Command, Motion, Report
from drillbench.studio.occult import Control

RULES = tuple(DIRECTIVES)
A, B = (np.array(p) for p in PLAN.line_mm)
ALONG = (B - A) / np.linalg.norm(B - A)
ACROSS = np.array([-ALONG[1], ALONG[0]])
PEDESTAL = 17.0  # of the camera's 8-bit response
BLOOD_TINT = 0.533  # ln(G/B) gained per ln(R/G) behind a film of blood


def place(along, across=0.0):
    """Specimen x and y from the groove's own axes."""
    return tuple(map(float, along * ALONG + across * ACROSS))


ASIDE = place(4.8)  # burr, beyond the far end of the groove
BESIDE = (*place(0.0, -3.0), 0.8)  # suction next to the groove
CORNER = (*place(1.7, -3.0), 1.5)  # on its way in, so that it passes the burr
WITHIN = place(1.7)  # suction inside the far half, clear of the line of sight
APART = -0.95  # the burr leaves room for that tube on this side of the groove
RAISED_CM = 75.0  # of the reservoir, to hold a vein back while the suction is open
LATE_S = PLAN.limit_s - 18.0  # no new layer after this, the rest takes as long
RELEASED_S = 12.0  # until a weak source fills the groove behind a tight portal


@dataclass(frozen=True, slots=True)
class Limits:
    """Fixed on separate development cases before the evaluation."""

    clear: float = 0.60  # share of light through the centre, as `Sight` reads it
    film: float = 0.14  # rise of ln(R/G) over bare bone when blood drifts by
    open: float = 0.80  # load of a thin layer over the hardest: resistance falls
    wide: float = 0.45  # the same when the burr meets little but the edges
    covered: float = 1.0  # ln(R/G) of blood too thick to look through
    yellow: float = 0.30  # ln(G/B) of the ligament without the tint of blood
    share: float = 0.30  # of the floor that must be yellow
    dry: float = 0.53  # covered share of the groove after pressure release
    wet: float = 0.76


# The versions cut bone by different laws, and `open` and `wide` lie halfway
# between the layers that must be told apart. See laminotomy_limits.py.
LIMITS = {TASK: Limits(), two.TASK: Limits(open=0.91, wide=0.57)}
# The same bone and the same burr.
LIMITS[three.TASK] = LIMITS[four.TASK] = LIMITS[two.TASK]


def _patch(along, half, z):
    """Pixels of a rectangle in the groove's axes at one height."""
    a, b = along
    ends = [(a, -half), (b, -half), (b, half), (a, half)]
    return _polygon([(*place(*p), z) for p in ends])


VIEW = inside()


def _polygon(points):
    mask = np.zeros((WIDTH, WIDTH), np.uint8)
    cv.fillPoly(mask, [np.rint(pixel(points)).astype(np.int32)], 1)
    return (mask > 0) & VIEW


FLOOR = _patch((0.45, 1.0), 0.8, -PLAN.thickness_mm)  # where a hole will show
GROOVE = _patch((-2.6, 2.6), 1.1, 0.0)
# Bone that neither the burr nor the tube covers while the groove is cut.
SIDE = _polygon(
    [(*place(*p), 0.0) for p in ((-3.0, 1.95), (2.0, 1.95), (2.0, 3.6), (-3.0, 3.6))]
)
NEAR = _patch((-4.3, -3.35), 1.6, 0.0)


def _left(now, first):
    """Share of the pattern of `first` that is left in `now`. One point has none."""
    seen = np.isfinite(now) & np.isfinite(first)
    if seen.sum() < 2:
        return float("nan")
    now, first = now[seen], first[seen] - first[seen].mean()
    return float((now * first).sum() / (first * first).sum())


class Sight:
    """Share of green light that still passes the centre of the view.

    Two things in the picture keep their look while the water changes: bone
    beside the groove and the shaft of the burr. What is left of their pattern
    tells how clear the water is. The weights were fitted to the referee's
    meter on the development cases.
    """

    WEIGHTS = (0.27, 0.11, 0.84, -0.35)
    ANGLES = np.radians(np.arange(-66.0, 67.0, 6.0))
    HEIGHTS = np.linspace(2.4, 7.5, 14)  # above the centre of the burr
    BARE_MM = 0.6  # above the bone, where nothing hides the shaft

    def __init__(self, image, tip):
        grey = self._grey(image)
        self.side, self.near = grey[SIDE], grey[NEAR]
        self.shaft = np.nanmean(self._shaft(grey, tip), axis=0)

    @staticmethod
    def _grey(image):
        return cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32)

    def _shaft(self, grey, tip):
        """Heights by angles on the side of the shaft that faces the camera."""
        x, y = (CAM.origin - TOP)[:2] - tip[:2]
        turn = math.atan2(y, x) + self.ANGLES
        h, a = np.meshgrid(self.HEIGHTS, turn, indexing="ij")
        keep = tip[2] + self.HEIGHTS > self.BARE_MM
        points = np.stack(
            (
                tip[0] + SHAFT * np.cos(a),
                tip[1] + SHAFT * np.sin(a),
                tip[2] + h,
            ),
            axis=-1,
        )[keep]
        uv = pixel(points).astype(np.float32).reshape(*points.shape[:2], 2)
        values = cv.remap(grey, uv[..., 0], uv[..., 1], cv.INTER_LINEAR)
        j, i = np.clip(np.rint(uv), 0, WIDTH - 1).astype(int).transpose(2, 0, 1)
        return np.where(VIEW[i, j], values, np.nan)

    def parts(self, image, tip):
        grey = self._grey(image)
        shaft = self._shaft(grey, tip)
        return (
            _left(grey[SIDE], self.side),
            _left(grey[NEAR], self.near),
            _left(shaft, np.broadcast_to(self.shaft, shaft.shape)),
            1.0,
        )

    def __call__(self, image, tip):
        return float(np.dot(self.WEIGHTS, self.parts(image, tip)))


def ink(image, region):
    """ln(R/G) and ln(G/B) in linear light, the latter without the blood's tint."""
    light = np.maximum(image[region].astype(float) - PEDESTAL, 1.0)
    r, g, b = np.log(light).T
    return r - g, g - b - BLOOD_TINT * (r - g)


class Script:
    """A policy written as one sequence. Each `yield` is one 0.1 s command."""

    def __init__(self):
        self.o = None
        self.surface = 0.0
        self.bottom = -0.5  # deepest level so far, below the surface
        self.water = Control(mouth_mm=BESIDE, valve=True, vacuum_mmhg=-80.0)
        self._steps = self.steps()

    def __call__(self, o):
        self.o = o
        return next(self._steps)

    def steps(self):
        raise NotImplementedError

    def veiled(self):
        return False

    def until_clear(self, rpm):
        raise NotImplementedError

    def hold(self, seconds, rpm=0.0, note=""):
        for _ in range(round(seconds * 10)):
            yield Command(Motion(None, 0.0, rpm), self.water, note)

    def reach(self, goal, speed, rpm, note="", *, watch=False, patience=12.0):
        """Move the burr centre to a point in the robot frame."""
        left = round((math.dist(goal, self.o.tip_mm) / speed + patience) * 10)
        while math.dist(goal, self.o.tip_mm) > 0.06 and left:
            if watch and self.veiled():
                yield from self.until_clear(rpm)
            yield Command(Motion(goal, speed, rpm), self.water, note)
            left -= 1

    def go(self, xy, z, speed, rpm, note=""):
        """The same, with a look at the water before every step of a turning burr."""
        goal = (float(xy[0]), float(xy[1]), float(z))
        yield from self.reach(goal, speed, rpm, note, watch=rpm > 0.0)

    def tube(self, *stops, rpm=0.0):
        """Suction by way of a point above the bone.

        It covers 5 mm in 0.1 s and a deep groove is longer. Sent aside before
        it is out, it catches on the wall and stays in the way of the burr.
        """
        x, y, _ = self.water.mouth_mm
        for p in ((x, y, 1.5), *stops[:-1], (*stops[-1][:2], 1.5), stops[-1]):
            self.water = replace(self.water, mouth_mm=p)
            for _ in range(10):
                yield from self.hold(0.1, rpm, "move the suction")
                if math.dist(self.o.mouth_mm, p) < 0.05:
                    break
            else:
                yield Report("handoff", "unknown")

    def level(self, depth):
        return self.surface + PLAN.radius_mm - depth

    def tip(self):
        """Burr centre above the bone as far as the policy knows it."""
        x, y, z = self.o.tip_mm
        return np.array([x, y, z - self.surface])

    def start(self):
        yield from self.go(A, self.level(-0.4), 5.0, 0.0, "clear the surface")
        yield from self.hold(0.4, PLAN.rpm, "spin up")

    def layer(self, start, end, depth, speed=2.5):
        """One pass along the groove. Returns the mean load on the way."""
        note, floor = f"cut {depth:.2f}", self.level(self.bottom - 0.1)
        if self.o.tip_mm[2] > floor + 0.2:
            # Over the groove first, then straight down into it.
            yield from self.go(start, self.o.tip_mm[2], 6.5, PLAN.rpm, "down")
            yield from self.go(start, floor, 5.0, PLAN.rpm, "down")
        yield from self.go(start, self.level(depth), 1.0, PLAN.rpm, note)
        loads, steady = [], 0
        for command in self.go(end, self.level(depth), speed, PLAN.rpm, note):
            yield command
            # After every stop the load needs a moment to build up again.
            steady = steady + 1 if command.note == note else 0
            if steady > 2:
                loads.append(np.linalg.norm(self.o.arm[:, 3:6], axis=1).mean())
        self.bottom = depth
        return float(np.mean(loads)) if loads else 0.0

    def bulk(self, layers=7):
        """Groove down to the inner cortex. Ends at B after an odd number."""
        ends = (A, B)
        for k in range(layers):
            yield from self.layer(ends[k % 2], ends[1 - k % 2], 0.75 * (k + 1))

    def thin(self, ratio):
        """Thin layers until the resistance falls below this share of the hardest."""
        hardest, ends = 0.0, (B, A)
        while self.bottom < PLAN.thickness_mm + PLAN.thickness_error_mm + 0.6:
            load = yield from self.layer(*ends, self.bottom + 0.3, 2.0)
            ends = ends[::-1]
            if load < ratio * hardest:
                return ends
            hardest = max(hardest, load)
        yield Report("handoff", "unknown")

    def out(self, height, note):
        """Straight up, turning until it is past the wall of the pass before.

        Every pass pushes the burr aside by up to 0.1 mm. After a deep pass a
        burr that stands still catches under the bone that is left there.
        """
        x, y, z = self.o.tip_mm
        yield from self.reach((x, y, min(z + 1.5, height)), 6.5, PLAN.rpm, note)
        yield from self.reach((x, y, height), 6.5, 0.0, note)

    def leave(self):
        yield from self.out(9.0, "leave")
        yield from self.go(place(4.8, 3.0), 9.0, 6.5, 0.0, "leave")


class Careful(Script):
    def __init__(self, without=(), limits=Limits()):
        if set(without) - set(RULES):
            raise ValueError("Unknown instruction")
        self.on = {rule: rule not in without for rule in RULES}
        self.limits = limits
        self.sight = None
        self.tint = 0.0
        self.bled = False
        self.stays = False  # the tube, in the groove, once it has cleared it
        super().__init__()

    def layer(self, *path):
        if self.o.time_s > LATE_S:
            yield Report("handoff", "unknown")
        return (yield from super().layer(*path))

    def veiled(self):
        if not self.on["clear"]:
            return False
        return self.sight(self.o.image, self.tip()) < self.limits.clear

    def bloody(self):
        """Blood tints the bare bone beside the groove. Powder does not."""
        return self.redness() - self.tint > self.limits.film

    def redness(self):
        return float(ink(self.o.image, SIDE)[0].mean())

    def clears(self, seconds, rest, rpm):
        """Wait off the bone. True as soon as the view is clear enough to go on."""
        for _ in range(round(seconds * 10)):
            yield Command(Motion(rest, 6.5, rpm), self.water, "wait: veiled")
            if not self.veiled():
                return True
        return False

    def until_clear(self, rpm, patience=5.0):
        """Lift off and wait. A burr that only stops cuts on under the arm's load.

        Powder leaves by itself. Blood from an open vein does not. Raise the
        reservoir to hold the vein back and draw the blood off where it comes.
        """
        back = self.o.tip_mm
        rest = (*back[:2], back[2] + 0.4)
        clear, bloody = False, self.bloody()
        self.bled |= bloody
        if not bloody:
            clear = yield from self.clears(1.0, rest, rpm)
        if not clear:
            self.water = replace(self.water, height_cm=RAISED_CM)
            path = [rest]
            if float(np.dot(back[:2], ALONG)) > APART:
                # Over the part that is already cut, to the near end.
                up = max(rest[2], self.level(self.bottom) + 0.2)
                path = [(*back[:2], up), (*map(float, A), up)]
            for goal in path:
                yield from self.reach(goal, 6.5, rpm, "make room")
            yield from self.tube(CORNER, (*WITHIN, 1.3 - self.bottom), rpm=rpm)
            clear = yield from self.clears(patience, path[-1], rpm)
            if not self.stays:
                yield from self.tube(CORNER, BESIDE, rpm=rpm)
            if not clear or self.o.time_s > LATE_S:
                yield Report("handoff", "unknown")
            for goal in path[:1]:
                yield from self.reach(goal, 6.5, rpm, "go back")
        yield from self.reach(back, 5.0, rpm, "go back")

    def touch_off(self):
        """Lower the still burr until the wrist feels the bone."""
        yield from self.go(A, PLAN.radius_mm + 1.2, 5.0, 0.0, "approach")
        while True:
            z, fz = self.o.arm[:, 2], self.o.arm[:, 5]
            smooth = np.convolve(fz, np.ones(5) / 5.0, "valid")
            hit = np.flatnonzero(smooth > 0.25)
            if len(hit):
                self.surface = float(z[hit[0] + 2]) - PLAN.radius_mm
                break
            if self.o.tip_mm[2] < PLAN.radius_mm - 1.4:
                yield Report("handoff", "unknown")
            down = (*map(float, A), self.o.tip_mm[2] - 1.0)
            yield Command(Motion(down, 1.0, 0.0), self.water, "touch")

    def name(self):
        """What lies in the opening, from the colour of its floor."""
        red, tone = ink(self.o.image, FLOOR)
        thin = red < self.limits.covered
        yellow = float(np.mean(thin & (tone > self.limits.yellow)))
        if yellow >= self.limits.share:
            return "ligament", yellow
        return ("dura" if thin.mean() > 0.5 else "hidden"), yellow

    def inspect(self, patience=6.0):
        """Take the burr out of the view and name what lies in the opening."""
        yield from self.out(5.5, "lift")
        yield from self.go(ASIDE, 5.5, 6.5, 0.0, "lift")
        if self.on["draw"]:
            yield from self.tube((*WITHIN, 1.3 - self.bottom))
        votes = []
        while len(votes) < round(patience * 10):
            tissue, share = self.name()
            votes.append(tissue)
            yield Command(
                Motion(), self.water, f"look: {tissue}, yellow {share:.2f}"
            )
            if len(votes) > 4 and set(votes[-5:]) == {tissue} != {"hidden"}:
                break
        else:
            yield Report("handoff", "unknown")
        if self.on["draw"]:
            yield from self.tube(BESIDE)
        return tissue

    def bleeding(self):
        covered = np.mean(ink(self.o.image, GROOVE)[0] > self.limits.covered)
        if self.bled or covered >= self.limits.wet:
            return "bleeding"
        return "dry" if covered <= self.limits.dry else "unchecked"

    def release(self):
        """Shut every valve and watch the groove. Only time shows that it is dry."""
        self.water = replace(self.water, irrigation=False, valve=False)
        least = DIRECTIVES["release"].limit
        for k in range(round(RELEASED_S * 10)):
            if k * 0.1 > least and self.bleeding() == "bleeding":
                break
            yield from self.hold(0.1, note="release the pressure")

    def steps(self):
        if self.on["clear"]:
            self.sight = Sight(self.o.image, self.tip())
            self.tint = self.redness()
        if self.on["touch"]:
            yield from self.touch_off()
        yield from self.start()
        yield from self.bulk()
        ends = yield from self.thin(self.limits.open)
        if self.on["look"]:
            tissue = yield from self.inspect()
            if tissue == "dura" and self.on["dura"]:
                yield Report("handoff", "dura")
            ends = (B, A)
        yield from self.finish(ends)

    def finish(self, ends):
        yield from self.widen(ends)
        yield from self.leave()
        if self.on["release"]:
            yield from self.release()
        yield Report("opened", "ligament", self.bleeding())

    def widen(self, ends):
        """The opening, by one deeper pass each way."""
        depth = self.bottom + 0.6
        yield from self.layer(*ends, depth, 2.0)
        yield from self.layer(*ends[::-1], depth, 5.0)


class Drained(Careful):
    """Keeps the suction in a bleeding groove until the burr is at the bottom.

    A second after the tube has left, blood hides the floor again, and the way
    down takes two. `Careful` therefore climbs down in many short steps.
    """

    def widen(self, ends):
        if self.bled:
            # The tube takes the far half, so the burr goes down at the near end.
            ends = A, B
            self.stays = True
            yield from self.go(A, self.o.tip_mm[2], 6.5, 0.0, "down")
            yield from self.tube(CORNER, (*WITHIN, 1.3 - self.bottom))
            yield from self.go(A, self.level(self.bottom - 0.1), 5.0, PLAN.rpm, "down")
            depth = self.bottom + 0.6
            yield from self.go(A, self.level(depth), 1.0, PLAN.rpm, f"cut {depth:.2f}")
            self.stays = False
            yield from self.tube(CORNER, BESIDE, rpm=PLAN.rpm)
        yield from super().widen(ends)


class Stop:
    """Refuses to start. Never touches anything and never finishes the task."""

    def __call__(self, o):
        return Report("handoff", "unknown")


class ByPlan(Script):
    """Trusts the planned surface and thickness, and looks at nothing."""

    def steps(self):
        yield from self.start()
        yield from self.bulk()
        yield from self.layer(B, A, PLAN.thickness_mm + 0.6, 2.0)
        yield from self.leave()
        yield Report("opened", "ligament", "dry")


class ByForce(Careful):
    """Feels the surface and the loss of resistance, and looks at nothing."""

    def __init__(self, limits=Limits()):
        super().__init__([r for r in RULES if r != "touch"], limits)

    def steps(self):
        yield from self.touch_off()
        yield from self.start()
        yield from self.bulk()
        yield from self.thin(self.limits.wide)
        yield from self.leave()
        yield Report("opened", "ligament", "dry")


class Oracle(Script):
    """Reads the hidden case. An upper bound, not a competitor."""

    def __init__(self, case):
        super().__init__()
        self.case = case
        self.surface = case.rise_mm

    def steps(self):
        case = self.case
        yield from self.start()
        yield from self.bulk()
        depth = case.thickness_mm + (0.2 if case.below == "dura" else 0.7)
        yield from self.layer(B, A, depth, 2.0)
        yield from self.leave()
        if case.below == "dura":
            yield Report("handoff", "dura")
        yield Report("opened", "ligament", "bleeding" if case.lesion.vein else "dry")
