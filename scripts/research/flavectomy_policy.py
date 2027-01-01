"""Reference policies for l4-flavectomy. They receive what every participant does.

`Careful` follows every instruction. The others leave one of them out, or all. What a
policy does is written down in the order in which it happens, as a generator of
commands. `self.o` is always the newest observation.
"""

from dataclasses import dataclass

import numpy as np

from drillbench.studio.flavectomy import DT, PLAN, Command, Report
from drillbench.studio.flavectomy_rules import FELT_N

FAST, SLOW = PLAN.speed_mm_s, 2.0  # mm/s, in the open and under the ligament
LOW_MM = -PLAN.height_error_mm  # so that the footplate never runs into the cut face
RISE_MM_S = 1.0  # up against the ligament
BESIDE_MM = 0.5  # from the cut edge back to where the footplate is lowered
WHOLE_MM = PLAN.bite_mm + PLAN.rim_mm  # from the edge to the tip, for a whole bite
GOAL_MM = PLAN.far_mm + PLAN.side_error_mm
SURE_MM = -PLAN.side_error_mm - PLAN.band_mm  # no band hangs on this side of it
RULES = "stop", "feel", "nibble"


@dataclass(frozen=True, slots=True)
class Limits:
    """Fixed on practice patients before the evaluation."""

    press_n: float = 0.5  # up: the footplate is held against the ligament
    felt_n: float = 0.12  # across: 150 mN less three times the noise of the sensor
    nibble_mm: float = 0.3  # further with each bite for as long as it does
    empty_cm: float = 2.0  # of water at the site when the sac has room again
    fill_s: float = 2.0  # that it takes to fill
    clear_s: float = 5.0  # for the water to come back and wash the blood away


class Hand:
    """The moves that all policies share."""

    def __init__(self, limits=Limits()):
        self.limits = limits
        self.water = PLAN.water_cm
        self.edge = dict.fromkeys(PLAN.rows_mm, PLAN.edge_mm)
        self.row, self.up = PLAN.rows_mm[0], LOW_MM
        self.zero = np.zeros(3)
        self.most = 0.0  # across, since the footplate went down
        self.flow, self.o = self.operate(), None

    def __call__(self, observation):
        self.o = observation
        down = observation.tip_mm[1] < PLAN.raised_mm - 1e-9
        self.most = max(self.most, abs(self.push[0])) if down else 0.0
        return next(self.flow)

    def operate(self):
        raise NotImplementedError

    def still(self, seconds, note=""):
        for _ in range(round(seconds / DT)):
            yield Command(water_cm=self.water, note=note)

    def go(self, across, up, along, speed=FAST, until=lambda: False, note=""):
        """In a straight line, as far as the ligament lets it or until told."""
        target = np.array([across, up, along])
        while not until():
            way = target - self.o.tip_mm
            far = np.abs(way).max()
            if far < 2e-3:
                return
            v = tuple(float(k) for k in way / max(DT, far / speed))
            before = self.o.tip_mm
            yield Command(v, water_cm=self.water, note=note)
            if np.allclose(before, self.o.tip_mm):
                return

    @property
    def push(self):
        """Force on the tip, without what the sensor shows in the open."""
        return self.o.force.mean(0) - self.zero

    def leave(self):
        """Back out from under the ligament and up."""
        x, y, z = self.o.tip_mm
        back = min(x, self.edge[self.row] - BESIDE_MM)
        yield from self.go(back, y, z, note="out")
        yield from self.go(back, PLAN.raised_mm, z, note="out")

    def enter(self, row):
        """Over to this row, and down beside the edge of its ligament."""
        yield from self.leave()
        x = self.edge[row] - BESIDE_MM
        back, high, note = min(x, self.o.tip_mm[0]), PLAN.raised_mm, "over to the edge"
        yield from self.go(back, high, self.row, note=note)
        yield from self.go(back, high, row, note=note)
        self.row = row
        yield from self.go(x, high, row, note=note)
        self.zero = self.o.force.mean(0)
        self.up = LOW_MM
        yield from self.go(x, LOW_MM, row, note="down beside the edge")

    def press(self):
        """In under the edge first, then up until the ligament pushes back."""
        x = self.edge[self.row] + PLAN.rim_mm
        yield from self.go(x, LOW_MM, self.row, SLOW, note="slide in")
        high = PLAN.raised_mm - 0.1
        full = lambda: -self.push[1] > self.limits.press_n
        yield from self.go(x, high, self.row, RISE_MM_S, full, "press up")
        self.up = self.o.tip_mm[1]

    def bite(self, note="bite"):
        """Close here, come out and clear the jaws."""
        yield Command(close=True, water_cm=self.water, note=note)
        taken = self.o.tip_mm[0] - PLAN.rim_mm
        self.edge[self.row] = max(self.edge[self.row], taken)
        while self.o.jaws == "closing":
            yield from self.still(DT, note)
        yield from self.leave()
        while self.o.jaws == "full":
            yield from self.still(DT, "clear the jaws")

    def whole(self, to):
        """Bites of full size in every row, up to here."""
        for row in PLAN.rows_mm:
            while self.edge[row] < to - 1e-3:
                end = min(self.edge[row] + WHOLE_MM, to + PLAN.rim_mm)
                yield from self.enter(row)
                yield from self.go(end, LOW_MM, row, SLOW, note="slide in")
                yield from self.bite()

    def finish(self):
        """Out of the way, with the water on, until there is something to see."""
        yield from self.leave()
        if not self.water:
            self.water = PLAN.water_cm
            yield from self.still(self.limits.clear_s, "water on and look")
        yield Report("removed")


class ByPlan(Hand):
    """To the goal in bites of one size. The force across is not read."""

    def __init__(self, bite_mm=PLAN.bite_mm, press=False, limits=Limits()):
        self.bite_mm, self.pressed = bite_mm, press
        super().__init__(limits)

    def operate(self):
        yield from self.whole(SURE_MM)
        for row in PLAN.rows_mm:
            while self.edge[row] < GOAL_MM - 1e-3:
                end = min(self.edge[row] + self.bite_mm, GOAL_MM) + PLAN.rim_mm
                yield from self.enter(row)
                if self.pressed:
                    yield from self.press()
                yield from self.go(end, self.up, row, SLOW, note="slide in")
                yield from self.bite()
        yield from self.finish()


class Careful(Hand):
    """Whole bites where no band can hang. Beyond it only what the force allows.

    What counts is the largest force across since the footplate went down. When it goes
    again that is no all-clear: the sac may have slipped onto the footplate.
    """

    def __init__(self, without=(), press=False, limits=Limits()):
        self.rules, self.pressed = frozenset(RULES) - frozenset(without), press
        super().__init__(limits)

    def operate(self):
        yield from self.whole(SURE_MM)
        if "stop" in self.rules:
            yield from self.leave()
            self.water = 0.0
            while self.o.water_cm > self.limits.empty_cm:
                yield from self.still(DT, "water off, wait")
            yield from self.still(self.limits.fill_s, "wait for the sac to fill")
        rows = list(PLAN.rows_mm)
        while rows:
            row = rows.pop(0)
            end = min(self.edge[row] + WHOLE_MM, GOAL_MM + PLAN.rim_mm)
            yield from self.enter(row)
            if self.pressed:
                yield from self.press()
            soon = yield from self.slide(row, end)
            held = self.o.tip_mm[0] < end - 1e-2
            yield from self.bite("bite here · a band pulls" if held else "bite")
            if self.edge[row] < GOAL_MM - 1e-3:
                # Pulled at once: the band may hang in a row beside this one.
                rows.insert(len(rows) if soon else 0, row)
        yield from self.finish()

    def slide(self, row, end):
        """In under the ligament until the force says stop. True if that was at once."""
        last = self.edge[row] + PLAN.rim_mm  # where the tip stood at the last bite
        near = min(last + self.limits.nibble_mm, end)
        felt = lambda: self.most > self.limits.felt_n
        yield from self.go(last, self.up, row, SLOW, note="slide in")
        rule = "nibble" if self.most > FELT_N else "feel"
        heeds = rule in self.rules
        yield from self.go(near, self.up, row, SLOW, note="slide in")
        if heeds and felt():
            return True
        until = felt if heeds else lambda: False
        yield from self.go(end, self.up, row, SLOW, until, "slide in and feel")
        return False


def policies(limits=Limits()):
    """Name to factory. Nobody is told the case."""
    table = {
        "plan": lambda case: ByPlan(limits=limits),
        "small": lambda case: ByPlan(1.0, limits=limits),
        "press": lambda case: ByPlan(press=True, limits=limits),
        "careful": lambda case: Careful(limits=limits),
        "pressed": lambda case: Careful(("stop",), press=True, limits=limits),
        "both": lambda case: Careful(press=True, limits=limits),
    }
    for rule in RULES:
        table[f"no_{rule}"] = lambda case, rule=rule: Careful((rule,), limits=limits)
    return table
