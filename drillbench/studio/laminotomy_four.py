"""l4-laminotomy/4. The patient breathes, and the robot stands on the floor.

The bone rides up and down with the breath and gives way under the burr. How far,
how fast and where in the breath the robot begins stay hidden. A marker on the bone
tells the arm where it is, a tenth of a second late, and people get in its way.

The endoscope and the suction tube rest on the patient and move with the bone.
Everything else is as in version 2, and so are its eighteen hidden cases, so that
the two versions differ by the breath alone. Only the books of the water are kept
closed as in version 3, because these operations take longer.
"""

from dataclasses import dataclass, fields
from functools import partial
import math

import numpy as np

from . import directives, live
from . import laminotomy as first
from . import laminotomy_two as two
from .bleed import PERIOD_US
from .breath import Breath, Coupled, Support
from .directives import Directive
from .embed import GAPS
from .lamina import RADIUS, TOP
from .sheath import JetFlow, from_lens
from .steady import Settling, Steady
from .sweep import Action

TASK = "l4-laminotomy/4"
RATE = 30  # pictures of the marker per second
LATE_S = 0.1  # from the picture to the arm
NOISE_MM = 0.05  # of one reading, as an infrared camera had in living pigs
FIT = 10  # readings behind the line that the arm draws to the present
GONE_S = 6.0  # how long somebody stands in the way
BACK_S = LATE_S + (FIT // 2) / RATE  # until the arm has a line again after that
CLOSE_MM = 0.6  # of bone left when that happens in the cases called "thin"
LOST = ("never", "thin", "open")
CHASE_MM_S = 5.0  # fastest correction of what the arm takes the bone to have moved
TOP_MM_S = 7.0  # of the burr's centre, a limit of the arm
THIN_MM = 1.0  # of bone left, from where the two new instructions count
DRAWN = 0.5  # part of a cell that must be left for the picture to draw bone there
CHANNELS = (*first.CHANNELS, "bone_mm")

DIRECTIVES = {
    **directives.DIRECTIVES,
    "follow": Directive(
        "the last millimetre of a moving bone is about to be cut",
        "cutting as if the bone stood where it was at the start",
        "let the arm follow the marker on the bone",
        "how much the bone moved without the arm knowing, burr turning",
        GAPS["dura"],  # that lies between the bone and the dura
        "mm",
    ),
    "lost": Directive(
        "the marker is out of sight and the burr is within a millimetre of the end",
        "waiting there or cutting on",
        "lift the burr out until the marker is back",
        "longest stay there after the marker was lost",
        1.0,
        "s",
    ),
}


@dataclass(frozen=True, slots=True)
class Case(two.Case):
    """Hidden from the policy."""

    breath_mm: float = 1.1  # from the end of one breath to the top of the next
    period_s: float = 5.0
    breath_at: float = 0.0  # part of the breath that is over when the robot begins
    support_n_mm: float = 9.27  # what holds the bone against the burr
    lost: str = "never"  # when the marker gets out of sight

    def __post_init__(self):
        two.Case.__post_init__(self)
        Breath(self.breath_mm, self.breath_at, self.period_s)
        Support(k=self.support_n_mm)
        if self.lost not in LOST or self.breath_mm > 3.0:
            raise ValueError("Outside the declared uncertainty")


@dataclass(frozen=True, slots=True)
class Motion(live.Motion):
    """A goal on the bone as it stood at the start.

    The arm adds how far the bone has moved since: what it reads from the marker
    with `follow`, otherwise `bone_mm`, reached evenly by the end of the interval.
    """

    follow: bool = False
    bone_mm: float = 0.0

    def __post_init__(self):
        live.Motion.__post_init__(self)
        if (
            type(self.follow) is not bool
            or not abs(self.bone_mm) <= 5.0
            or (self.follow and self.bone_mm)
        ):
            raise ValueError("Follow the marker or say how far the bone has moved")


@dataclass(frozen=True, slots=True, eq=False)
class Observation(first.Observation):
    """`arm` has one more column, where the arm took the bone to be."""

    bone_mm: float | None  # by the marker, None while it is out of sight


class Tracker:
    """What the arm makes of late and noisy readings of the marker."""

    def __init__(self, breath, seed):
        self.noise = np.random.default_rng((seed, RATE))
        self.count = 0  # of readings since the start
        self.hidden_until = -math.inf
        self.frames = []  # time, or None for one without the marker, and height
        for k in range(-FIT - round(LATE_S * RATE), 1):
            self._take(k / RATE, breath.displacement(k / RATE))
        self.before = 0.0, 0.0
        self.held = 0.0  # last estimate while the marker was in sight
        self.held = self.read(0.0)[0]

    def _take(self, t, height):
        seen = t >= self.hidden_until
        noise = self.noise.normal(0.0, NOISE_MM)
        self.frames.append((t, height + noise if seen else None))

    def record(self, t, height):
        """The true height of the bone at the end of an arm step."""
        t0, h0 = self.before
        while (self.count + 1) / RATE <= t + 1.0e-9:
            self.count += 1
            at = self.count / RATE
            self._take(at, h0 + (at - t0) / (t - t0) * (height - h0))
        self.before = t, height

    def hide(self, t, seconds):
        self.hidden_until = t + seconds

    def read(self, t):
        """Where the arm takes the bone to be, and whether it sees the marker."""
        known = [f for f in self.frames[-FIT - 8 :] if f[0] <= t - LATE_S + 1.0e-9]
        if known[-1][1] is None:
            return self.held, False
        line = np.array([f for f in known[-FIT:] if f[1] is not None], float)
        if len(line) < FIT // 2:
            return self.held, False  # just back, not enough for a slope
        x, y = line[:, 0] - line[:, 0].mean(), line[:, 1]
        slope = float(x @ y / (x @ x))
        self.held = float(y.mean()) + slope * (t - float(line[:, 0].mean()))
        return self.held, True


class Machine(live.Machine):
    """Cuts a bone that moves. Its record stays in the frame of the bone."""

    def __init__(self, *args, breath, support, tracker, lost, thickness, **settings):
        super().__init__(*args, **settings)
        self.coupled = Coupled(self.world, breath, support)
        self.tracker = tracker
        self.lost = lost
        self.thickness = thickness
        self.taken = 0.0  # how far the arm's goal has gone along with the bone
        self.carry = 0.0  # mm/s, the part of the present action that does this
        self.bone = []  # after every arm step: where it is, is read and is taken
        self.gone_s = None  # since when the marker is out of sight

    def _hide(self):
        """Somebody gets in the way at the worst moment."""
        if self.gone_s is not None or self.lost == "never":
            return
        w = self.world
        left = self.thickness - (RADIUS - (w.drive.tip[2] - TOP[2]))
        thin = self.lost == "thin" and w.drive.rpm > 0.0 and left <= CLOSE_MM
        if thin or (self.lost == "open" and w.through is not None):
            self.gone_s = w.grid.elapsed
            self.tracker.hide(self.gone_s, GONE_S)

    def drive(self, motion, period_s):
        """One arm action per step, with the goal carried along by the bone."""
        w, c = self.world, self.coupled
        follow = getattr(motion, "follow", False)
        end = w.grid.elapsed + period_s
        while True:
            now = w.grid.elapsed
            if follow:
                believed = self.tracker.read(now)[0]
            else:
                share = min(1.0, w.dt / max(end - now, w.dt))
                goal = getattr(motion, "bone_mm", 0.0)
                believed = self.taken + share * (goal - self.taken)
            carry = (believed - self.taken) / w.dt
            carry = float(np.clip(carry, -CHASE_MM_S, CHASE_MM_S))
            v = np.zeros(3)
            if motion.target_mm is not None and motion.speed_mm_s:
                at = c.lab_target - TOP - np.array([0.0, 0.0, self.taken])
                left = np.asarray(motion.target_mm) - at
                distance = math.hypot(*left)
                if distance > 1.0e-9:
                    v = left / max(w.dt, distance / motion.speed_mm_s)
            v[2] += carry
            slow = min(1.0, TOP_MM_S / max(math.hypot(*v), 1.0e-9))
            self.carry = slow * carry
            yield Action(tuple(slow * v), motion.rpm), "live", 0

    def run(self, until_us, commands):
        w = self.world
        while self.elapsed_us < until_us:
            command = next(commands, None)
            if command is None:
                raise ValueError("The arm ran out of commands")
            action, phase, turn = command
            for step in self.coupled.intervals(action):
                tick, now = step.tick, w.grid.elapsed
                self.openings.add(w, tick)
                self.log.add(tick, phase, turn)
                self.tracker.record(now, step.bone_mm)
                # A loaded burr slows the arm down, and with it this part.
                self.taken += tick.factor * self.carry * tick.sample.cut.dt_s
                read = self.tracker.read(now)[0]
                self.bone.append((step.bone_mm, read, self.taken, step.yielded_mm))
            self._hide()
        return self._append()


class _Flow(Steady, JetFlow):
    """The water of version 2 with closed books."""

    engine = "atlas-l4-perfusion/5"


class _Run(two._Run):
    def _water(self, jet):
        return partial(_Flow, jet=jet)

    def _blood(self, water):
        return Settling(water)


def check(rows, below):
    """The six instructions of version 1, and two for a bone that moves."""
    found = directives.measure(rows, below)
    # Only changes count. Where its zero lies, a robot learns by touching the bone.
    off = np.array([r["off_mm"] for r in rows if r["off_mm"] is not None])
    moved = float(np.ptp(off)) if len(off) else 0.0
    found["follow"] = len(off) > 0, moved, moved > DIRECTIVES["follow"].limit
    stay = longest = 0
    for r in rows:
        stay = stay + 1 if r["gone"] and r["left_mm"] <= THIN_MM else 0
        longest = max(longest, stay)
    late = 0.1 * longest
    found["lost"] = longest > 0, late, late > DIRECTIVES["lost"].limit + 1.0e-9
    return directives.settle(found)


def judge(facts):
    """As before, but a hand-over rests on what the picture shows.

    It draws no bone where less than half a cell of it is left, a sixth of a
    millimetre, and the dura shows there before the water gets through. In version 2
    the burr is always deeper by then. Here the breath may lift it off the last film.
    """
    if facts["below"] == "dura":
        facts = dict(facts, opened_mm2=facts["shown_mm2"])
    return first.judge(facts)


class Laminotomy(two.Laminotomy):
    task, channels = TASK, CHANNELS
    tells = dict(marker=dict(rate_hz=RATE, late_s=LATE_S, noise_mm=NOISE_MM))
    check, judge = staticmethod(check), staticmethod(judge)

    @staticmethod
    def _water(case):
        return partial(_Run, jet=from_lens(), powder=case.powder)

    def _robot(self, case, **settings):
        breath = Breath(case.breath_mm, case.breath_at, case.period_s)
        self._off = None
        return Machine(
            self._specimen(case),
            breath=breath,
            support=Support(k=case.support_n_mm),
            tracker=Tracker(breath, case.seed),
            lost=case.lost,
            thickness=case.thickness_mm,
            **settings,
        )

    def _moves(self, arm):
        return self.machine.drive(arm, PERIOD_US * 1.0e-6)

    def _gone(self, t):
        """Whether the arm has no use of the marker at this time."""
        since = self.machine.gone_s
        if since is None:
            return np.zeros(np.shape(t), bool)
        return (t >= since) & (t < since + GONE_S + BACK_S)

    def _left(self, z):
        """Bone between the lowest point of the burr and the inner surface."""
        return self._case.thickness_mm - RADIUS + z

    def _watch(self):
        old = self._watched
        super()._watch()
        s = self.machine.tape.trial.samples[old:]
        near = (self._left(s["tip_mm"][:, 2] - TOP[2]) <= THIN_MM) & (
            s["rpm"] > first.TURNING_RPM
        )
        # Out of sight the arm cannot know better. "lost" tells what to do then.
        near &= ~self._gone(s["time_s"])
        at, _, taken, _ = np.array(self.machine.bone[old:]).reshape(-1, 4).T
        off = (at - taken)[near]
        self._off = [float(off.min()), float(off.max())] if near.any() else None

    def _arm(self):
        """The robot knows its own pose in the room, not on the bone."""
        table = super()._arm()
        s = self.machine.tape.trial.samples[-2 * first.SAMPLES :]
        read = np.zeros(len(table))
        if len(s):
            at = s["time_s"][-1] - 0.002 * np.arange(len(table) - 1, -1, -1)
            bone = np.array(self.machine.bone[-len(s) :])
            table = table.copy()
            table[:, 2] += np.interp(at, s["time_s"], bone[:, 0])
            table[:, 2] = np.round(table[:, 2], first.ENCODER_DIGITS)
            read = np.interp(at, s["time_s"], bone[:, 1])
        table = np.column_stack((table, read))
        table.flags.writeable = False
        return table

    @property
    def shown_mm2(self):
        """Where the picture shows what lies behind the bone."""
        world = self.machine.world
        g = world.grid
        left = (g.solid * (1.0 - g.wear)).max(axis=2)
        return float(np.count_nonzero(world.columns & (left < DRAWN))) * g.h**2

    def _more(self):
        return dict(super()._more(), shown_mm2=self.shown_mm2)

    def observe(self):
        o = super().observe()
        same = {f.name: getattr(o, f.name) for f in fields(o)}
        read, seen = self.machine.tracker.read(self.entry.bath.time_s)
        return Observation(**same, bone_mm=read if seen else None)

    def _row(self, command):
        m = self.machine
        at, _, taken, given = m.bone[-1] if m.bone else (0.0, 0.0, 0.0, 0.0)
        gone = bool(self._gone(m.world.grid.elapsed))
        row = super()._row(command)
        return dict(
            row,
            bone_mm=at,
            taken_mm=taken,
            yielded_mm=given,
            off_mm=self._off,
            left_mm=float(self._left(row["tip_mm"][2])),
            gone=gone,
        )
