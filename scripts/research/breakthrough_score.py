"""Referee only. Compare sensor events to the actual opening and gap clocks.

The uninterrupted trace can score every early alarm. It cannot predict what
the arm would do during a withdrawal. Use only the physical forks for that.
"""

from collections import Counter
from statistics import median
from drillbench.studio.lamina import Lamina
from .breakthrough_fit import TARGET_US
from .breakthrough_signal import HZ, PACKET

COST_S = 1.3
GAP_MM = 0.6
THIN_MM = 0.17
SAMPLE_US = 1_000_000 // HZ
SHELL = Lamina().shell
TRANSITION = Lamina().transition
STAGES = ("outer", "trabecular", "transition", "entry", "inner")


def region(d, thickness):
    """Nominal axial location of the pole, not a classification of all cutting teeth."""
    if thickness + d < SHELL + TRANSITION:
        return "outer"
    if d < -SHELL - TRANSITION:
        return "trabecular"
    if d < -SHELL:
        return "transition"
    if d < -SHELL + 0.2:
        return "entry"
    return "inner"


def retreat(record, i):
    # b = arm_z + depth + constant. Rounding of z contributes at most 1 µm.
    j = i - PACKET
    if j < 0:
        return False
    z, d = record["arm"][:, 2], record["depth_mm"]
    return bool((z[i] - z[j]) + (d[i] - d[j]) <= -0.05)


def us(seconds):
    return round(seconds * 1e6)


def score(indices, info, record, thickness):
    """All premature activations, then the first independent post-opening alarm."""
    thin = info.get("thin_s")
    start = info["first_s"]
    gap = info["first_dura_s"]
    false = []
    post = None
    for sample in indices:
        i = int(sample)
        t = (i + 1) * SAMPLE_US
        d = float(record["depth_mm"][i])
        if start is None or t < us(start):
            false.append(
                [
                    i,
                    region(d, thickness),
                    retreat(record, i),
                    thin is not None and t >= us(thin),
                ]
            )
            continue
        edge = (i // PACKET + 1) * PACKET
        action = edge * SAMPLE_US
        post = dict(
            sample=i,
            alarm_us=t - us(start),
            action_us=action - us(start),
            depth_mm=d,
            advance_mm=d - info["first_depth_mm"],
            ready_depth_mm=float(record["depth_mm"][edge - 1]),
            before_contact=gap is None or action < us(gap),
        )
        break
    return dict(false=false, post=post)


def declaration(info, record, thickness):
    i = [round(info["time_s"] * HZ) - 1] if info["outcome"] == "opened" else []
    return score(i, info, record, thickness)


def mid(values):
    data = [x for x in values if x is not None]
    return median(data) if data else None


def summarize(records, openings):
    """Medians are conditional on a post-opening signal. Always return its denominator."""
    n = len(records)
    false = [f for r in records for f in r["false"]]
    count = Counter(f[1] for f in false)
    thin = sum(f[3] for f in false)
    post = [r["post"] for r in records if r["post"] is not None]
    first = [r["post"] for r in records if r["post"] is not None and not r["false"]]
    early = [p for p in first if p["before_contact"]]
    return dict(
        trials=n,
        openings=openings,
        false=len(false),
        thin_false=thin,
        other_false=len(false) - thin,
        false_trials=sum(bool(r["false"]) for r in records),
        false_per_trial=len(false) / n if n else None,
        by_region={k: count[k] for k in STAGES},
        retreat=sum(f[2] for f in false),
        extra_s=round(COST_S * len(false), 1),
        post=len(post),
        missed=openings - len(post),
        post_with_earlier_false=len(post) - len(first),
        first_before_contact=len(early),
        first_timely=sum(p["action_us"] <= TARGET_US for p in early),
        alarm_ms=mid(p["alarm_us"] / 1000 for p in post),
        action_ms=mid(p["action_us"] / 1000 for p in post),
        depth_mm=mid(p["depth_mm"] for p in post),
        advance_mm=mid(p["advance_mm"] for p in post),
        ready_depth_mm=mid(p["ready_depth_mm"] for p in post),
    )


def response(info, reference, branch):
    """End the attempt at its first response. Score even failures to open."""
    first = info["first_s"]
    if branch is None:
        declared = info["outcome"] == "opened"
        start = info["time_s"]
        report_us = us(start) if declared else None
        pre = info["deepest_mm"]
        post = reference.get("lift.peak_mm") if declared else None
        raised = reference.get("lift.raised_mm") if declared else None
        opened_mm2 = info["opened_mm2"]
    else:
        declared = True
        start = branch["action_s"]
        report_us = (branch["sample"] + 1) * SAMPLE_US
        pre = branch["pre_peak_mm"]
        post = branch["peak_mm"]
        raised = branch["raised_mm"]
        opened_mm2 = branch["pre_mm2"]
    opened = first is not None and us(first) <= us(start)
    premature = declared and (first is None or report_us < us(first))
    peak = max(pre, post) if post is not None else pre
    return dict(
        action_s=start,
        fallback=branch is None,
        declared=declared,
        opened=opened,
        opened_mm2=opened_mm2,
        premature=premature,
        unsealed_on_lift=(not opened and branch["opened_s"] is not None)
        if branch
        else None,
        before_lift=pre >= GAP_MM,
        contact=peak >= GAP_MM,
        peak_mm=peak,
        raised_mm=raised,
    )


def compare(original, reaction):
    """Count spared crossings and lost openings on the very same specimens."""
    c = Counter()
    for old, new in zip(original, reaction, strict=True):
        if old["contact"] and not new["contact"]:
            c["averted_open" if new["opened"] else "averted_aborted"] += 1
        c["new_contact"] += int(not old["contact"] and new["contact"])
        c["closed_early"] += int(old["opened"] and not new["opened"])
    return {
        k: c[k]
        for k in ("averted_open", "averted_aborted", "new_contact", "closed_early")
    }
