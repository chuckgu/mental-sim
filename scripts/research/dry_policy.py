"""Run the version 4 arm policies with clear sight and no water controls."""

from drillbench.studio import dry
from drillbench.studio import laminotomy as first
from drillbench.studio import laminotomy_four as four
from . import laminotomy_policy as policy
from . import laminotomy_riding as ride

POLICIES = ("force", "still", "follow", "stay", "go_on", "feel", "feel_twice")
WATER = ("clear", "draw", "release")


class Clear:
    """Keep the lift, five votes and repeat pass. Only the sensor changes."""

    def name(self):
        return self.seen.tissue or "bone", self.seen.area_mm2

    def bleeding(self):
        return "dry"  # discarded before returning to the simulator


class Looking(Clear, ride.Looking):
    pass


class Turning(Clear, ride.Turning):
    pass


class Policy:
    def __init__(self, name, *, limits=None):
        limits = limits or policy.LIMITS[four.TASK]
        if name == "force":
            self.inner = self.act = policy.ByForce(limits)
            return
        kind = Turning if name == "feel_twice" else Looking
        self.inner = kind(WATER, limits)
        wrapper = {
            "still": None,
            "follow": ride.Watching,
            "stay": ride.Staying,
            "go_on": ride.Riding,
            "feel": ride.Feeling,
            "feel_twice": ride.Pressing,
        }[name]
        self.act = wrapper(self.inner) if wrapper else self.inner

    def __call__(self, o):
        self.inner.seen = o.seen
        # Riding.relative needs the normal observation structure. These unused
        # placeholders never come from a hidden case or enter the policy stream.
        public = four.Observation(
            o.time_s, o.tip_mm, o.arm, None, None, False, False, None, None, o.bone_mm
        )
        choice = self.act(public)
        if isinstance(choice, first.Report):
            return dry.Report(choice.outcome, choice.tissue)
        move = choice.arm
        if isinstance(move, four.Motion):
            return move
        return four.Motion(move.target_mm, move.speed_mm_s, move.rpm)


def operate(case, name, *, fast=True, limits=None):
    env = dry.Dry(case, fast=fast)
    agent = Policy(name, limits=limits)
    o = env.observe()
    while not env.done:
        o = env.step(agent(o))
    return env
