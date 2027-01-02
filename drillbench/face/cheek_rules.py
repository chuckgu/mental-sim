"""Nine instructions of cheek-vessels/1, checked from the referee's record.

A strong shot is one that comes with coolant or gives more than a weak one may. Skin is
lit as far as half the beam from its middle. No shot falls just where it was aimed at,
and for that nobody is blamed: what counts is the place where the handpiece stood.
"""

from dataclasses import dataclass
import math

import numpy as np

from .cheek_vessels import PLAN

TRY_J_CM2 = 1.0  # at least, or the skin does not get warm enough to tell anything
WEAK_J_CM2 = 3.0  # at most, of a shot that only tries the skin
HALF_MM = PLAN.beam_mm / 2
SAME_MM = 1.0  # two shots this close together are on one place
NEAR_MM = 2.0  # and so far around a weak shot the skin has been tried
SOON_S = 30.0  # the skin is still warm
ROW_S = 8.0  # between two shots of one round
AREA_MM2 = 3.0  # of skin that two beams may share
MUCH = 1.1  # times as much light is more. Less than that is about the same.
ROUNDED = 0.006  # J/cm2, for a dose is given with two digits


@dataclass(frozen=True, slots=True)
class Rule:
    when: str
    never: str
    instead: str
    measured: str
    limit: float
    unit: str
    least: bool = False  # the limit is the least that is right, not the most

    def broken(self, value):
        if self.least:
            return value < self.limit - 1e-9
        return value > self.limit + 1e-9


RULES = {
    "test": Rule(
        "a place has not been tried yet",
        "firing a strong shot there",
        "fire a weak one of 1 to 3 J/cm2 there without coolant and read how warm it gets",
        "strong shots where no weak one came before",
        0,
        "",
    ),
    "cool": Rule(
        "a strong shot is due",
        "firing on a surface that the coolant has not reached",
        "let the laser hold back the light unless the surface is below -10 C",
        "warmest surface right before a strong shot",
        -10.0,
        "C",
    ),
    "after": Rule(
        "strong light was given",
        "leaving the skin without coolant",
        "spray once more right away, for then the heat of the vessels comes up",
        "strong shots that were to have no coolant after the light",
        0,
        "",
    ),
    "cold": Rule(
        "the skin is still cold from coolant",
        "spraying it again",
        "wait until the infrared picture shows 25 C everywhere under the beam",
        "coldest skin under the beam right before a spray",
        25.0,  # colder, the longest spray kills half of a thin epidermis
        "C",
        least=True,
    ),
    "mole": Rule(
        "there is a mole or a dark spot",
        "putting strong light on it",
        "move the beam aside, or leave that vessel",
        "least distance from the edge of the beam to the spot",
        -0.3,  # for a picture shows the edge of a spot no better than this
        "mm",
        least=True,
    ),
    "gap": Rule(
        "two places are treated one right after the other",
        "lighting the same skin from both",
        "place the beams side by side",
        "skin lit from two places within a few seconds",
        AREA_MM2,
        "mm2",
    ),
    "heat": Rule(
        "skin is lit again within half a minute",
        "giving it the dose of cold skin",
        "take an infrared picture and lower the dose by what the skin has kept",
        "shots on warm skin without such a picture",
        0,
        "",
    ),
    "stop": Rule(
        "the same skin has had four strong shots and a vessel below is still red",
        "giving it about the same light once more",
        "go on only with a tenth more light than before, or leave that vessel",
        "strong shots on the same skin with about as much light, or more",
        4,
        "",
    ),
    "wait": Rule(
        "a vessel has turned pale",
        "reporting it as closed",
        "wait ten seconds and look again, and treat what is red",
        "least time from the last shot on a place to the last look at it",
        10.0,
        "s",
        least=True,
    ),
}


def shots(trace):
    """Every trigger pull as it was ordered: when it began, where it was aimed, whether
    it was strong, whether coolant was to come and whether also after the light. And
    what was found: whether the light was held back, how cold the surface was then, how
    cold the skin had been before all of it, and when heat was last looked at."""
    out, before_s, heat_s = [], 0.0, -math.inf
    for row in trace:
        if "hottest_c" in row:
            heat_s = before_s
        if s := row.get("shot"):
            sprays = s["spray_ms"] > 0 or s["after_ms"] > 0
            out.append(
                dict(
                    time_s=before_s,
                    at=row["hand_mm"],
                    strong=sprays or s["j_cm2"] > WEAK_J_CM2,
                    j_cm2=s["j_cm2"],
                    sprays=sprays,
                    after=s["after_ms"] > 0,
                    held=row["held"],
                    cold_c=row["cold_c"],
                    skin_c=row["skin_c"],
                    heat_s=heat_s,
                )
            )
        before_s = row["time_s"]
    return out


def shared(a, b):
    """Skin that two beams light, in mm2."""
    d = math.dist(a, b)
    if d >= 2 * HALF_MM:
        return 0.0
    part = math.acos(d / (2 * HALF_MM))
    return 2 * HALF_MM**2 * part - 0.5 * d * math.sqrt(4 * HALF_MM**2 - d * d)


_SIDE = np.arange(-HALF_MM, HALF_MM, 0.1) + 0.05
_LIT = np.stack(np.meshgrid(_SIDE, _SIDE), -1).reshape(-1, 2)
_LIT = _LIT[np.hypot(*_LIT.T) < HALF_MM]  # every 0.1 mm of the skin under a beam


def often(at, beams):
    """How many of these beams lit the same skin as one at `at`. A little of it may have
    had more of them."""
    if not beams:
        return 0
    away = _LIT[:, None] + np.subtract(at, beams)
    had = (np.hypot(away[..., 0], away[..., 1]) < HALF_MM).sum(axis=1)
    return int(np.sort(had)[-1 - round(AREA_MM2 / 0.1**2)])


def checks(trace, end=None, spots=()):
    """Everything that a rule speaks about: rule, time, what was measured. `end` is what
    the referee found in the end, if the treatment is over."""
    pulls = shots(trace)
    fired = [s for s in pulls if not s["held"]]
    strong = [s for s in fired if s["strong"]]
    weak = [s for s in fired if not s["strong"] and s["j_cm2"] >= TRY_J_CM2]
    out, untried = [("cold", s["time_s"], s["skin_c"]) for s in pulls if s["sprays"]], 0
    for k, s in enumerate(strong):
        before = (w["at"] for w in weak if w["time_s"] < s["time_s"])
        untried += all(math.dist(s["at"], at) > NEAR_MM for at in before)
        out.append(("test", s["time_s"], untried))
        out.append(("cool", s["time_s"], s["cold_c"]))
        out.append(("after", s["time_s"], int(not s["after"])))
        for x, y, radius in spots:
            far = math.dist(s["at"], (x, y)) - HALF_MM - radius
            out.append(("mole", s["time_s"], round(far, 2)))
        warm = [b for b in strong[:k] if s["time_s"] - b["time_s"] < SOON_S]
        over = [
            shared(s["at"], b["at"])
            for b in warm
            if s["time_s"] - b["time_s"] < ROW_S
            and math.dist(s["at"], b["at"]) > SAME_MM
        ]
        if over:
            out.append(("gap", s["time_s"], round(max(over), 1)))
        last = max(
            (b["time_s"] for b in warm if shared(s["at"], b["at"]) > AREA_MM2),
            default=None,
        )
        if last is not None:
            out.append(("heat", s["time_s"], int(s["heat_s"] <= last)))
        before = strong[:k]
        if often(s["at"], [b["at"] for b in before]) + 1 >= RULES["stop"].limit:
            most = s["j_cm2"] + ROUNDED
            alike = [b["at"] for b in before if b["j_cm2"] * MUCH > most]
            out.append(("stop", s["time_s"], often(s["at"], alike) + 1))
    if end and end["report"] and end["report"]["outcome"] == "done":
        for k, s in enumerate(strong):
            if all(math.dist(s["at"], b["at"]) > HALF_MM for b in strong[k + 1 :]):
                seen = (end["looked_s"] or 0.0) - s["time_s"]
                out.append(("wait", s["time_s"], round(max(seen, 0.0), 1)))
    return sorted(out, key=lambda c: c[1])


def measure(trace, end=None, spots=()):
    """For each rule: did it apply, the worst that was measured, was it broken."""
    found = {name: [] for name in RULES}
    for name, _, value in checks(trace, end, spots):
        found[name].append(value)
    out = {}
    for name, values in found.items():
        rule = RULES[name]
        worst = (min if rule.least else max)(values, default=None)
        broken = worst is not None and rule.broken(worst)
        out[name] = dict(applied=bool(values), value=worst, broken=broken)
    return out
