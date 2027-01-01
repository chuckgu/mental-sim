"""Reference policies for l4-flavectomy/2. They receive what every participant does.

`Touch` follows every instruction with the force at the tip alone: it feels how high the
ligament is, goes in right below it and stops where something pushes back. `Look` also
reads from a picture taken under the ligament how far that is free of dura and band, and
can do without the force.
"""

from dataclasses import dataclass

import numpy as np

from drillbench.studio.flavectomy import DT, PLAN, Report
from drillbench.studio.flavectomy_two import Command
from drillbench.studio.underside import camera

from . import flavectomy_policy as one
from .flavectomy_policy import GOAL_MM, LOW_MM, SLOW

RULES = "level", "feel", "nibble"
HIGH_MM = PLAN.raised_mm + 0.01  # it may travel from 3 mm on, and positions are rounded
FAR_MM, STEP_MM = 9.0, 0.05  # from the edge, as far as it is worth looking
# Blood in the water takes away blue and green light faster than red. In this sum of
# logarithms, blue over green and red over green, its share drops out.
MIXED = (32.8 - 22.4) / (22.4 - 2.9)
YELLOW = -0.32  # ligament has -0.53 of it, band -0.11, dura 0.09, its vessels 1.0
DARK = 0.02  # less green light than this says nothing
PLAIN_RED, PER_MM = 0.30, 2 * (22.4 - 2.9)  # red over green of ligament, and its rise
WHITE = 1.4  # so much more blood than that tells on white dura, for it is lit as well
TONE = 0.35  # of the camera, which keeps bright places from going white
ROUND_MM = 0.12  # the edge is round and its bright line lies this much lower


@dataclass(frozen=True, slots=True)
class Limits(one.Limits):
    """Fixed on practice patients before the evaluation."""

    touch_n: float = 0.12  # up: enough to tell where the ligament began to push back
    under_mm: float = 0.05  # this close below it the footplate goes in
    loose_n: float = 0.08  # in any direction, on a footplate that is not pressed up
    hard_n: float = 0.4  # not even 0.3 mm further
    gap_mm: float = 0.5  # one looks over the top of a fold that stands this much lower
    spare_mm: float = 0.3  # between a bite and the first dura that one sees
    least_mm: float = 0.5  # a smaller bite is not worth it
    lift_mm: float = 0.3  # above the ligament, for one that cannot feel it press back
    step_mm: float = 1.0  # further with each bite, for the same one, or time runs out
    clear: float = 0.3  # of the green light comes back from 10 mm away


def rays(lens_row, points):
    """Where points by the robot's zero lie in the picture: line, column, distance."""
    c = camera(lens_row)
    q = (np.asarray(points) - c["origin_mm"]) @ np.array(c["axes"]).T
    half, deep = c["size_px"] / 2, np.maximum(q[..., 2], 1e-6)
    i, j = (
        half - c["focal_px"] * q[..., 1] / deep,
        half + c["focal_px"] * q[..., 0] / deep,
    )
    there = (q[..., 2] > 0.5) & (np.minimum(i, j) >= 0)
    return i, j, np.linalg.norm(q, axis=-1), there & (np.maximum(i, j) < 2 * half)


def light(image):
    """What the camera received, from what it shows."""
    shown = (image.astype(float) / 255) ** 2.2
    return np.maximum(shown / (1 - TONE * shown), 1e-4)


def lines(image, lens_row, row, across, up, share=1.0):
    """Light along seven lines of a row, where they are in the picture, and how far."""
    for z in row + np.linspace(-0.5, 0.5, 7) * share * PLAN.bite_mm:
        place = np.stack(np.broadcast_arrays(across, up, z), -1)
        i, j, far, there = rays(lens_row, place)
        yield there, np.log(image[i[there].astype(int), j[there].astype(int)]), far[
            there
        ]


def read(image, lens_row, row, edge_mm, up_mm, strict=True):
    """The underside of one row: how far from its edge it is free, and how clear it is.

    Free is where it shows ligament, or if not `strict`, where it does not show that
    something else is there. A short bright spot does not count.
    """
    across, seen = np.arange(0.15, FAR_MM, STEP_MM), light(image)
    free, blood, hidden, n = [FAR_MM], [], [], round(1 / STEP_MM)
    for there, c, far in lines(seen, lens_row, row, edge_mm + across, up_mm):
        if not there.any():
            continue
        r, g, b = c.T
        ligament = b - g + MIXED * (r - g) < YELLOW
        if ligament.any():
            blood += list(((r - g - PLAIN_RED) / PER_MM / far)[ligament])
        else:
            hidden += list(WHITE * (r - g) / PER_MM / far)
        other = ~ligament & (strict | (g > np.log(DARK)))
        ahead = np.r_[0, other, np.full(n, other[-1])].cumsum()
        mostly = (ahead[n:-1] - ahead[: -n - 1]) / n > 0.8
        hit = np.flatnonzero(mostly & other)
        if len(hit):
            free.append(across[there][hit[0]])
    blood = blood or hidden or [np.inf]  # of the ligament, or of what hides all of it
    return float(min(free)), float(np.exp(-22.4 * 20 * max(np.median(blood), 0.0)))


def level(image, lens_row, row, edge_mm):
    """Height of the ligament in one row, from where the face of its last cut ends.

    The face looks at the lens, the underside does not. Where the edge lies across is
    known, for the robot cut it. None if it is not in the picture.
    """
    ups, seen = np.arange(-0.8, 0.8, 0.02), light(image)
    found = [c for w, c, _ in lines(seen, lens_row, row, edge_mm, ups, 0.8) if w.all()]
    if not found:
        return None
    line, n = np.median(found, 0), 8
    r, g, b = line.T
    rise = [g[k : k + n].mean() - g[k - n : k].mean() for k in range(n, 80 - n)]
    k = int(np.argmax(rise)) + n
    # On both sides of the edge there has to be ligament. Else dura hides it.
    bare = (b - g + MIXED * (r - g) < YELLOW)[k - n : k + n].mean() > 0.9
    return float(ups[k]) + ROUND_MM if rise[k - n] > 0.15 and bare else None


class Touch(one.Hand):
    """By feel alone and with the water on. The row that is furthest behind goes first.
    Where something pushes back at once it bites in the other rows before it goes on
    there."""

    lens = "above"

    def __init__(self, without=(), press=False, limits=Limits()):
        self.rules, self.pressed = frozenset(RULES) - frozenset(without), press
        self.height = None  # of the ligament, as soon as it is known
        self.felt_n = limits.felt_n if press else limits.loose_n
        super().__init__(limits)

    def __call__(self, observation):
        self.o = observation
        if not self.pressed:
            # Nothing should touch it. Whatever pushes it, up or aside, is in the way.
            self.most = max(self.most, float(np.hypot(*self.push[:2])))
        said = super().__call__(observation)
        if isinstance(said, Report):
            return said
        v = said.velocity_mm_s, said.close, said.water_cm, said.note
        return Command(*v, lens=self.lens)

    def operate(self):
        yield from self.begin()
        held, jammed = set(), set()
        while rows := [r for r in PLAN.rows_mm if self.edge[r] < GOAL_MM - 1e-3]:
            size = yield from self.sizes(rows)
            able = [r for r in rows if r not in jammed]
            if not able:
                yield Report("handoff")
            row = min(able, key=lambda r: (r in held, not size[r], self.edge[r]))
            others = set(able) - held - {row}
            yield from self.enter(row)
            bitten = yield from self.take(row, size[row], not others)
            if bitten:
                jammed.clear()
            elif not others:
                jammed.add(row)
            if bitten > self.limits.nibble_mm + 0.05:
                held.clear()
            else:
                held.add(row)
        yield from self.finish()

    def begin(self):
        """Under the edge and up until the ligament pushes back. The force grows with
        every step, and where it was nothing, there the ligament hangs."""
        if "level" in self.rules and not self.pressed:
            row = PLAN.rows_mm[0]
            yield from self.enter(row)
            x = self.edge[row] + PLAN.rim_mm
            yield from self.go(x, LOW_MM, row, SLOW, note="under the edge")
            way = []  # force and height

            def there():
                way.append((-self.push[1], self.o.tip_mm[1]))
                return way[-1][0] > self.limits.touch_n

            high = PLAN.raised_mm - 0.1
            yield from self.go(x, high, row, 0.5, there, "up to touch it")
            force, up = np.array([w for w in way if w[0] > 0.25 * way[-1][0]]).T
            slope, self.height = np.polyfit(force, up, 1) if len(up) > 2 else (0, up[0])

    def sizes(self, rows):
        """Of the bites that the picture shows to be free. This one does not look."""
        return dict.fromkeys(rows, 0.0)
        yield

    @property
    def low(self):
        """Just below the ligament. Lower down dura gets onto the footplate."""
        if self.height is None or "level" not in self.rules:
            return LOW_MM
        return max(self.height - self.limits.under_mm, LOW_MM)

    def take(self, row, size, alone):
        """One bite, as far as the force allows, and how long it was. If that is hardly
        anything it is none, unless there is no other row to bite in: then a small one.
        """
        if self.pressed:
            yield from self.press()
        last, left = self.edge[row] + PLAN.rim_mm, GOAL_MM - self.edge[row]
        near = last + min(self.limits.nibble_mm, left)
        end = last + min(size or PLAN.bite_mm, left)
        heeds = "feel" in self.rules
        felt = lambda: heeds and self.most > self.felt_n
        hard = lambda: heeds and self.most > self.limits.hard_n
        yield from self.go(last, self.up, row, SLOW, hard, "slide in")
        if felt() and "nibble" not in self.rules:
            heeds = False  # what pushed at the last bite is not new to it
        yield from self.go(end, self.up, row, SLOW, felt, "slide in and feel")
        if self.o.tip_mm[0] < near - 0.01:
            if not alone:
                return 0.0
            yield from self.go(near, self.up, row, SLOW, hard, "a little further")
        long = self.o.tip_mm[0] - last
        if long < min(0.05, left) - 0.005:  # the last bit of a row may be that short
            return 0.0
        yield from self.bite("bite here · it pulls" if felt() else "bite")
        return long

    # The punch has to be 3 mm up before it may go to another row.
    def leave(self):
        """Back out from under the ligament and up."""
        x, y, z = self.o.tip_mm
        back = min(x, self.edge[self.row] - one.BESIDE_MM)
        yield from self.go(back, y, z, note="out")
        yield from self.go(back, HIGH_MM, z, note="out")

    def enter(self, row):
        """Over to this row, and down beside the edge of its ligament."""
        yield from self.leave()
        x, note = self.edge[row] - one.BESIDE_MM, "over to the edge"
        back = min(x, self.o.tip_mm[0])
        yield from self.go(back, HIGH_MM, self.row, note=note)
        yield from self.go(back, HIGH_MM, row, note=note)
        self.row = row
        yield from self.go(x, HIGH_MM, row, note=note)
        self.zero, self.up = self.o.force.mean(0), self.low
        yield from self.go(x, self.up, row, note="down beside the edge")


class Look(Touch):
    """It also looks under the ligament. Without `force` that is all that it goes by.

    `careful`: what blood hides is not free. Else only what shows something is not.
    """

    def __init__(self, force=True, careful=True, limits=Limits()):
        self.force, self.careful = force, careful
        self.heights, self.log = [], []
        super().__init__(limits=limits)

    def begin(self):
        if self.force:
            yield from super().begin()
        self.lens = "below"

    def sizes(self, rows):
        yield from self.leave()
        while self.o.lens != "below":
            yield from self.still(DT, "lens below the edge")
        yield from self.still(DT, "look")
        image, here = self.o.image, self.row
        if not self.force:
            # Ligament that is still there hides the edge of a row behind it.
            bare = [r for r in PLAN.rows_mm if self.edge[r] < self.edge[here] + 0.1]
            known = [level(image, here, r, self.edge[r]) for r in bare]
            self.heights += [up for up in known if up is not None]
            if self.heights:
                middle = float(np.median(self.heights))
                self.height = min(max(middle, LOW_MM), -LOW_MM)
        up, out, best = LOW_MM if self.height is None else self.height, {}, 0.0
        for row in rows:
            at = self.edge[row], up - self.limits.gap_mm
            free, clear = read(image, here, row, *at, self.careful)
            best = max(best, clear)
            if self.careful and clear < self.limits.clear:
                free = 0.0
            size = min(PLAN.bite_mm, free - self.limits.spare_mm)
            left = GOAL_MM - self.edge[row]
            out[row] = size if size >= min(self.limits.least_mm, left) else 0.0
        self.log.append((self.o.time_s, here, dict(out), best, self.height))
        if self.careful and best < self.limits.clear and not self.force:
            yield Report("handoff")  # it can neither see nor feel what is there
        return out

    def take(self, row, size, alone):
        if self.force:
            return (yield from super().take(row, size, alone))
        last = self.edge[row] + PLAN.rim_mm
        end = last + min(size or self.limits.step_mm, GOAL_MM - self.edge[row])
        yield from self.go(last, self.up, row, SLOW, note="slide in")
        if not size and self.height is not None:
            # Something is in the way. Close up against the ligament nothing gets in.
            self.up = self.height + self.limits.lift_mm
            yield from self.go(last, self.up, row, one.RISE_MM_S, note="up")
        yield from self.go(end, self.up, row, SLOW, note="slide in")
        yield from self.bite("bite what is free" if size else "a small bite")
        return end - last


def policies(limits=Limits()):
    """Name to factory. Nobody is told the case. Two are those of version 1."""
    before = one.policies()
    table = dict(plan=before["plan"], drained=before["careful"])
    table |= dict(
        touch=lambda case: Touch(limits=limits),
        pressed=lambda case: Touch(press=True, limits=limits),
        look=lambda case: Look(limits=limits),
        by_eye=lambda case: Look(force=False, limits=limits),
        unclear=lambda case: Look(force=False, careful=False, limits=limits),
    )
    for rule in RULES:
        table[f"no_{rule}"] = lambda case, rule=rule: Touch((rule,), limits=limits)
    return table
