"""Three safety instructions of l4-flavectomy/2, checked from the referee's record.

Dura gets onto the footplate through the gap that is left below the ligament, and it
comes with hardly any force. `level` forbids that gap wherever the robot has not just
seen that nothing is in the way. Without the gap a band has to drag the dura in, and
that can be felt: `feel` and `nibble` are those of version 1, from the first bite on.
"""

from . import flavectomy_rules as one
from .flavectomy import PLAN
from .flavectomy_rules import TIGHT_MM, Rule, ways

CLEAR = 0.2  # of the green light comes back from 10 mm away, or one has seen nothing

RULES = {
    "level": Rule(
        "the picture from below has not just shown that nothing is in the way",
        "going under the ligament with the footplate below it",
        "touch it from below and go in at that height, or press up against it",
        "largest gap between footplate and ligament before such a bite",
        0.25,
        "mm",
    ),
    "feel": one.RULES["feel"],
    "nibble": one.RULES["nibble"],
}


def nearest(r):
    """The row in which the punch is."""
    return min(range(3), key=lambda k: abs(PLAN.rows_mm[k] - r["tip_mm"][2]))


def blind(trace):
    """Every bite into what was not seen to be free: when, and the gap before it.

    What counts is the last clear picture from below with the punch out of the way,
    taken since the bite before. None in `room_mm`: nothing was there at all.
    """
    out, seen, gap, before = [], None, None, None
    for r in trace:
        row = nearest(r)
        if r["tip_mm"][1] >= PLAN.raised_mm - 1e-9:
            gap = None
            if r["lens"] == "below" and r["clear"] >= CLEAR:
                seen = r["room_mm"]
        elif r["gap_mm"] is not None:
            gap = max(gap or 0.0, r["gap_mm"])
        if "bite_mm" in r:
            far = r["edges_mm"][row] - before["edges_mm"][row] if before else 0.0
            free = seen and (seen[row] is None or far <= seen[row] + TIGHT_MM)
            if gap is not None and not free:
                out.append((r["time_s"], gap))
            seen = None
        before = r
    return out


def checks(trace):
    """Everything that a rule speaks about: rule, time, what was measured, broken. For
    `feel` and `nibble` a way in without a bite counts only if it went too far."""
    limit = {name: rule.limit + 1e-9 for name, rule in RULES.items()}
    out = [("level", t, gap, gap > limit["level"]) for t, gap in blind(trace)]
    last = {}  # way in to the last bite of every row
    for way in ways(trace):
        bite, before = "bite_mm" in way, last.get(way["row"])
        if bite:
            last[way["row"]] = way
        if way["felt"] is None:
            continue
        # The same force as at the last bite, or a new one further on.
        same = before and way["felt"] <= before["tip"] + TIGHT_MM
        name, start = ("nibble", before["tip"]) if same else ("feel", way["felt"])
        value = way["far"] - start
        if bite or value > limit[name]:
            out.append((name, way["time_s"], round(value, 3), value > limit[name]))
    return sorted(out, key=lambda c: c[1])


def measure(trace):
    """For each rule: did it apply, the worst that was measured, was it broken."""
    found = {name: [] for name in RULES}
    for name, _, value, broken in checks(trace):
        found[name].append((value, broken))
    return {
        name: dict(
            applied=bool(v),
            value=max((x for x, _ in v), default=None),
            broken=any(b for _, b in v),
        )
        for name, v in found.items()
    }
