"""Reference policies for l4-laminotomy/4. What a robot does about a breathing patient.

The policies of version 2 know a bone that stands still, and they stay as they are.
`Riding` shows them everything as seen from the bone and hands their goals to the arm
together with how far the bone has moved. The policies differ in where they have that
from, and in what they do when the marker is out of sight.
"""

from dataclasses import fields

import numpy as np

from drillbench.studio.breath import Breath
from drillbench.studio.laminotomy import Command, Observation, Report
from drillbench.studio.laminotomy_four import Motion
from drillbench.studio.live import Motion as Move

from .laminotomy_policy import A, B, FLOOR, PLAN, ByForce, Drained, Oracle, ink

BONY = 0.03  # ln(G/B): bone and its powder read 0.10 to 0.12, clean dura -0.1
CLEAR_MM = 4.0  # lifted by this much, still in the groove. The bone may come after
INSIDE_MM = 0.5  # above the bone, from where a lost marker does not matter
SURE = 3  # readings in a row before the burr goes back
PATIENCE_S = 20.0
PRESS_N = 0.5  # on the still burr that rests on the bone
REST_S = 1.5  # there, to find the surface
SPRING_N_MM = 17.0  # of the arm, to know how far to aim below the bone
LISTEN_S = 12.5  # two of the longest breaths
PERIODS_S = np.arange(4.0, 6.2, 0.01)
FIRM_N = 2.0  # when it rides again. The arm is stiffer, so about twice this arrives
FIRM_S = 6.0  # more than the longest breath
WAVES = 8  # sines and cosines that make up a breath


class Looking(Drained):
    """Goes one layer deeper if the floor turns out to be bone.

    The load also falls when the bone moves away from the burr. Then the inner
    cortex is still shut, and version 2 would take what it sees for dura.
    """

    depth = 0.0  # goal of the layer under way
    thinning = False  # every layer may be the last, and nobody has seen the floor

    def touch_off(self):
        """Stays on the bone for a while. One reading of the marker is too rough."""
        yield from super().touch_off()
        x, y, z = self.o.tip_mm
        found = []
        for _ in range(round(REST_S * 10)):
            z += (float(self.o.arm[:, 5].mean()) - PRESS_N) / SPRING_N_MM
            yield self.order((x, y, z), 2.0, 0.0, "touch")
            found += self.o.arm[self.o.arm[:, 5] > 0.15, 2].tolist()
        if found:
            self.surface = float(np.mean(found)) - PLAN.radius_mm

    def order(self, goal, speed, rpm, note):
        return Command(Move(goal, speed, rpm), self.water, note)

    def name(self):
        tissue, yellow = super().name()
        if tissue == "dura":
            red, tone = ink(self.o.image, FLOOR)
            if np.median(tone[red < self.limits.covered]) > BONY:
                tissue = "bone"
        return tissue, yellow

    def layer(self, start, end, depth, speed=2.5):
        self.depth = depth
        return (yield from super().layer(start, end, depth, speed))

    def thin(self, ratio):
        self.thinning = True
        return (yield from super().thin(ratio))

    def look(self, patience=6.0):
        tissue = yield from super().inspect(patience)
        self.thinning = tissue == "bone"
        return tissue

    def inspect(self, patience=6.0):
        tissue = yield from self.look(patience)
        while tissue == "bone":
            if self.bottom >= PLAN.thickness_mm + PLAN.thickness_error_mm + 0.6:
                yield Report("handoff", "unknown")
            yield from self.layer(B, A, self.bottom + 0.3, 2.0)
            tissue = yield from self.look(patience)
        return tissue

    def skip(self, tissue):
        """Goes on behind `inspect`. The floor was named in a break of the layer."""
        self.bottom = self.depth

        def rest():
            if tissue == "dura":
                yield Report("handoff", "dura")
            yield from self.finish((B, A))

        self._steps = rest()


class Turning(Looking):
    """Lets the burr turn until it has left the bone.

    In the evaluation of version 4 a burr that stopped in its groove caught there
    when the bone moved. It never did while it turned.
    """

    def out(self, height, note):
        x, y, z = self.o.tip_mm
        free = max(z, min(PLAN.radius_mm + self.surface + INSIDE_MM, height))
        yield from self.reach((x, y, free), 6.5, PLAN.rpm, note)
        yield from self.reach((x, y, height), 6.5, 0.0, note)


class Riding:
    """Carries a policy for a still bone. The marker tells where the bone is."""

    def __init__(self, inner):
        self.inner = inner
        self.water = None
        self.o = None

    def __call__(self, o):
        self.o = o
        return self.carry(self.inner(self.relative()))

    def height(self):
        """How far the bone has moved, for the last arm samples."""
        return self.o.arm[:, 8]

    def relative(self):
        """The same observation without the breath."""
        o, bone = self.o, self.height()
        same = {f.name: getattr(o, f.name) for f in fields(Observation)}
        arm = o.arm[:, :8].copy()
        arm[:, 2] -= bone
        x, y, z = o.tip_mm
        return Observation(**dict(same, arm=arm, tip_mm=(x, y, z - float(bone[-1]))))

    def carry(self, command):
        if isinstance(command, Report):
            return command
        self.water = command.water
        a = command.arm
        arm = Motion(a.target_mm, a.speed_mm_s, a.rpm, **self.along())
        return Command(arm, command.water, command.note)

    def along(self):
        return dict(follow=True)

    def order(self, goal, speed, rpm, note):
        arm = Motion(goal, speed, rpm, **self.along())
        return Command(arm, self.water, note)


class Watching(Riding):
    """Gets out when the marker is lost, and goes back when it is there again.

    Meanwhile it looks at the floor. The marker may be lost just as the bone opens,
    and then there may be nothing left to go back for.
    """

    def __init__(self, inner):
        super().__init__(inner)
        self.aside = None  # moves that come before the policy's own

    def __call__(self, o):
        self.o = o
        if self.aside is None and o.bone_mm is None and self.inside():
            self.aside = self.leave()
        if self.aside is not None:
            command = next(self.aside, None)
            if command is not None:
                return command
            self.aside = None
        return super().__call__(o)

    def tip(self):
        return self.relative().tip_mm

    def inside(self):
        return self.tip()[2] < PLAN.radius_mm + self.inner.surface + INSIDE_MM

    def rpm(self):
        return PLAN.rpm if self.o.arm[-1, 6] > 0.0 else 0.0

    def leave(self):
        """Straight up and wait there. The burr turns until it is out of its bed."""
        x, y, z = self.tip()
        rpm, up = self.rpm(), z + CLEAR_MM
        yield from self.move((x, y, up), 6.5, rpm, "marker lost: up")
        if self.inner.thinning:
            tissue = yield from self.through(self.inner.look())
            if tissue != "bone":
                self.inner.skip(tissue)
                if tissue != "dura":
                    yield from self.wait(None, 0.0)
                return
            up = self.tip()[2]
            yield from self.move((x, y, up), 6.5, 0.0, "marker lost: back")
        yield from self.wait((x, y, up), 0.0)
        yield from self.spin(rpm)
        yield from self.move((x, y, z + 0.3), 5.0, rpm, "go back")
        yield from self.move((x, y, z), 1.0, rpm, "go back")

    def through(self, steps):
        """Moves of the policy itself, while its own sequence stands still."""
        while True:
            self.inner.o = self.relative()
            try:
                command = next(steps)
            except StopIteration as done:
                return done.value
            yield self.carry(command)

    def move(self, goal, speed, rpm, note):
        for _ in range(30):
            if np.linalg.norm(np.subtract(goal, self.tip())) < 0.1:
                return
            yield self.order(goal, speed, rpm, note)

    def spin(self, rpm):
        for _ in range(4 if rpm else 0):
            yield self.order(None, 0.0, rpm, "spin up")

    def wait(self, goal, rpm):
        seen = 0
        for _ in range(round(PATIENCE_S * 10)):
            seen = seen + 1 if self.o.bone_mm is not None else 0
            if seen >= SURE:
                return
            yield self.order(goal, 6.5, rpm, "marker lost: wait")
        yield Report("handoff", "unknown")


class Staying(Watching):
    """Stops the burr and waits where it is, as a robot does that only halts."""

    def leave(self):
        rpm = self.rpm()
        yield from self.wait(None, 0.0)
        yield from self.spin(rpm)


class Feeling(Riding):
    """Has no marker. Rides on the bone with the still burr for two breaths."""

    def __init__(self, inner):
        super().__init__(inner)
        self.water = inner.water
        self.first = self.listen()
        self.wave = None  # heights over one breath, by time since `since`
        self.since = self.period = 0.0

    def __call__(self, o):
        self.o = o
        if self.first is not None:
            command = next(self.first, None)
            if command is not None:
                return command
            self.first = None
        return super().__call__(o)

    def bone(self, t):
        if self.wave is None:
            return np.zeros_like(np.asarray(t, float))
        at = (np.asarray(t, float) - self.since) % self.period
        return np.interp(at, self.wave[0], self.wave[1])

    def height(self):
        n = len(self.o.arm)
        return self.bone(self.o.time_s - 0.002 * np.arange(n - 1, -1, -1))

    def along(self):
        return dict(bone_mm=float(self.bone(self.o.time_s + 0.1)))

    def listen(self):
        """Down to the bone, ride on it, and see after what time it repeats."""
        yield from self.down()
        t, z, _ = (yield from self.ride(LISTEN_S, PRESS_N))[::10].T
        self.learn(t, np.convolve(np.pad(z, 2, "edge"), np.ones(5) / 5.0, "valid"))
        yield self.up()

    def down(self):
        x, y = map(float, A)
        five = np.ones(5) / 5.0
        while np.convolve(self.o.arm[:, 5], five, "valid").max() < 0.25:
            z = self.o.tip_mm[2]
            if z < PLAN.radius_mm - 3.0:
                yield Report("handoff", "unknown")
            fast = z > PLAN.radius_mm + 2.7
            yield self.order((x, y, z - 1.0), 5.0 if fast else 1.0, 0.0, "touch")

    def ride(self, seconds, press):
        """The still burr rests on the bone. Time, height and force of every sample."""
        x, y = map(float, A)
        rows, goal = [], self.o.tip_mm[2]
        for _ in range(round(seconds * 10)):
            n, z = len(self.o.arm), self.o.arm[:, 2]
            t = self.o.time_s - 0.002 * np.arange(n - 1, -1, -1)
            rows.append(np.column_stack((t, z, self.o.arm[:, 5])))
            # Where the bone will be, and a little below, so that the burr stays on it.
            soon = z[-1] + (z[-10:].mean() - z[:10].mean()) * 0.1 / (0.002 * (n - 10))
            old, goal = goal, float(soon) - press / SPRING_N_MM
            speed = float(np.clip(abs(goal - old) / 0.1, 0.05, 6.0))
            yield self.order((x, y, goal), speed, 0.0, "feel the breath")
        return np.concatenate(rows)

    def up(self):
        z = self.o.tip_mm[2] - float(self.bone(self.o.time_s)) + 1.0
        return self.order((*map(float, A), z), 5.0, 0.0, "feel the breath")

    def learn(self, t, z):
        def differ(period):
            later = t[t <= t[-1] - period]
            return np.mean((np.interp(later + period, t, z) - z[: len(later)]) ** 2)

        self.period = float(min(PERIODS_S, key=differ))
        self.since = float(t[-1]) - self.period
        at = np.linspace(0.0, self.period, 101)
        wave = np.interp(self.since + at, t, z)
        if self.since - self.period >= t[0]:
            wave = 0.5 * (wave + np.interp(self.since + at - self.period, t, z))
        wave += (wave[0] - wave[-1]) * at / self.period  # closes the circle
        # The arm has not gone along so far, so its present place is zero.
        here = np.interp((self.o.time_s - self.since) % self.period, at, wave)
        self.wave = at, wave - here


class Pressing(Feeling):
    """Rides once more, pressing harder, and learns how far the bone gives way.

    A rising bone meets more force and is pushed back. `Feeling` takes the bone's
    place for its breath, and on a soft support it was wrong by up to 0.8 mm.
    """

    give = 0.0  # mm that the bone yields to 1 N

    def listen(self):
        yield from self.down()
        light = yield from self.ride(LISTEN_S, PRESS_N)
        firm = yield from self.ride(FIRM_S, FIRM_N)
        self.fit(np.concatenate((light, firm)))
        yield self.up()

    def fit(self, rows):
        """Height = a wave that repeats - give x force. The best period of all."""
        rows = rows.reshape(-1, 10, 3).mean(axis=1)[5:]  # 20 ms each
        t, z, force = rows[rows[:, 2] > 0.05].T
        k = 2.0 * np.pi * np.arange(1, WAVES + 1)

        def waves(share):
            return np.hstack((np.cos(np.outer(share, k)), np.sin(np.outer(share, k))))

        def fitted(period):
            m = np.column_stack((np.ones_like(t), -force, waves(t / period)))
            x = np.linalg.lstsq(m, z, rcond=None)[0]
            return float(np.mean((m @ x - z) ** 2)), float(period), x

        _, self.period, x = min(map(fitted, PERIODS_S), key=lambda v: v[0])
        self.give = float(x[1])
        at = np.linspace(0.0, self.period, 101)
        wave = waves(at / self.period) @ x[2:]
        # The arm has not gone along so far, so its present place is zero.
        self.wave = at, wave - np.interp(self.o.time_s % self.period, at, wave)


class Knowing(Riding):
    """Is told the breath, the height and the thickness. An upper bound."""

    def __init__(self, case):
        super().__init__(Oracle(case))
        self.breath = Breath(case.breath_mm, case.breath_at, case.period_s)

    def height(self):
        n = len(self.o.arm)
        t = self.o.time_s - 0.002 * np.arange(n - 1, -1, -1)
        return np.array([self.breath.displacement(v) for v in t])

    def along(self):
        return dict(bone_mm=self.breath.displacement(self.o.time_s + 0.1))


def policies(limits):
    """Name to factory, as in laminotomy_study. Only the last is told the case."""
    return {
        "force": lambda case: ByForce(limits),
        "still": lambda case: Looking((), limits),
        "follow": lambda case: Watching(Looking((), limits)),
        "stay": lambda case: Staying(Looking((), limits)),
        "go_on": lambda case: Riding(Looking((), limits)),
        "feel": lambda case: Feeling(Looking((), limits)),
        "oracle": Knowing,
    }


def later(limits):
    """Written because of what the evaluation showed. See `laminotomy_study.later`."""
    return {
        "feel_out": lambda case: Feeling(Turning((), limits)),
        "feel_twice": lambda case: Pressing(Turning((), limits)),
    }
