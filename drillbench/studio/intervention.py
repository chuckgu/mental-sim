"""Counterfactual retraction tests on simulated requests and measured motion."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from ..atlas.env import MAX_STEPS
from .catalog import clean_document
from .competition import clean, violation
from .core import MAX_PATHS, check, integer
from .exchange import attribution, data
from .fixtures import digest
from .instrument import sample_project

FORMAT = "drillbench.retraction/1"
RULES = ("clearance", "load", "either")
LABELS = ("unchanged", "prevented", "persisted", "missed", "unnecessary", "introduced")


def decide(obs, request, rule):
    """See only the current policy observation and the proposed request."""
    check(rule in RULES)
    down = {"drill": obs["feed_mm_s"], "fine": 1.0, "lower": 7.0}
    if request not in down:
        return None
    queued = obs["queued"]
    travel = 0.1 * (down.get(queued, 0.0) + down[request])
    extent = obs["tool_radius_mm"] * obs["tool_aspect"]
    if obs["tool"] == "blade":
        extent = math.hypot(0.21, 0.85, 0.80)
    if queued and queued.startswith("mount_"):
        # The swap may fail. Bound both tools using the largest permitted extent.
        extent = max(extent, 2.1 * 1.3)
    gap = (
        min(obs["position_mm"][2], obs["commanded_mm"][2])
        - obs["planned_plane"]
        - extent
    )
    budget = gap - obs["bound_mm"] - travel
    reasons = []
    if rule in ("clearance", "either") and budget <= 0:
        reasons.append("clearance")
    if rule in ("load", "either") and obs["peak_n"] >= obs["load_limit_n"]:
        reasons.append("load")
    if reasons:
        return dict(
            reasons=reasons,
            budget_mm=budget,
            planned_gap_mm=gap,
            bound_mm=obs["bound_mm"],
            travel_mm=travel,
            peak_n=obs["peak_n"],
            limit_n=obs["load_limit_n"],
        )


def metrics(audit):
    s = audit["signals"]
    summary = audit["summary"]
    score = audit["score"]
    result = dict(
        score,
        min_tool_clearance_mm=summary["min_tool_clearance_mm"],
        guard_overlap_samples=summary["guard_overlap_samples"],
    )
    samples = {
        "crossing": s["clearance_mm"] < 0,
        "guard": s["guard_overlap"],
        "spill": s["overrun_mm3"] > 0,
        "protected": s["protected_n"] > 0,
        # Tissue states advance at even ticks. The held value after a tool
        # change belongs to the previous instrument until the next update.
        "ligament": (s["tool"] == "drill")
        & (s["ligament_n"] > 1e-6)
        & (np.arange(len(s["step"])) % 2 == 0),
    }
    first = {k: float(s["time_s"][np.argmax(v)]) for k, v in samples.items() if v.any()}
    check(bool(first) == violation(result))
    return dict(
        violation=bool(first),
        qualified=clean(result),
        first_events_s=first,
        first_event_s=min(first.values(), default=None),
        parked=score["parked"],
        digest=audit["document"]["project"]["paths"][audit["document"]["index"]][
            "digest"
        ],
        clearance_mm=summary["min_tool_clearance_mm"],
        peak_n=score["peak_n"],
        guard_samples=summary["guard_overlap_samples"],
        coverage_pct=score["coverage"],
        spill_mm3=score["spill"],
        cut_mm3=score["cut"],
    )


def response(before, after, a, b, tick, lag):
    start = tick * 50
    apply = (tick + lag) * 50
    # The request changes immediately. The existing queue, applied action
    # and every mechanical state stay identical through the lag interval.
    for key in a.keys() - {"request"}:
        check(np.array_equal(a[key][: apply + 1], b[key][: apply + 1]))
    delivered = apply < len(b["time_s"]) - 1
    if delivered:
        check(b["applied"][apply + 1] == "lift")
    t = float(b["time_s"][start])

    def occurred(item, seconds):
        first = item["first_event_s"]
        return first is not None and first <= seconds

    z = b["tip_mm"][start:, 2]
    deepest = start + int(np.argmin(z))
    return dict(
        issued_s=t,
        applies_s=float(b["time_s"][apply]) if delivered else None,
        first_sample_s=float(b["time_s"][apply + 1]) if delivered else None,
        occurred_before_request=occurred(before, t),
        occurred_in_queue=not occurred(before, t)
        and occurred(after, float(b["time_s"][apply])),
        deepest_after_s=float(b["time_s"][deepest]),
        further_advance_mm=float(z[0] - z.min()),
        extra_cut_mm3=float(b["cut_mm3"][-1] - b["cut_mm3"][start]),
        post_min_clearance_mm=float(b["clearance_mm"][start:].min()),
    )


def evaluate(engine, doc, *, rule="clearance", at=None):
    """Replay a selected path, then replace its request suffix with lift."""
    clean_document(doc)
    check(rule in RULES and (at is None or integer(at, 0, MAX_STEPS - 1)))
    p = doc["project"]
    parent = doc["index"]
    obs = []
    original = sample_project(engine, doc, observations=obs)
    a = original["signals"]
    before = metrics(original)
    decision = None
    for tick, sensor in enumerate(obs):
        proposal = str(a["request"][tick * 50 + 1])
        info = (
            decide(sensor, proposal, rule)
            if at is None
            else (dict(reasons=["manual"]) if tick == at else None)
        )
        if info is not None:
            decision = dict(
                tick=tick, queued=sensor["queued"], proposal=proposal, **info
            )
            break
    paired = doc
    after, b, details = before, a, None
    if decision:
        tick = decision["tick"]
        edit = dict(parent=parent, start=tick, count=MAX_STEPS - tick, action="lift")
        index = next(
            (i for i, node in enumerate(p["paths"]) if edit.items() <= node.items()),
            None,
        )
        if index is None:
            if len(p["paths"]) >= MAX_PATHS:
                raise ValueError("Branch limit reached")
            index = len(p["paths"])
            p = engine.fork(p, **edit)
        paired = clean_document(dict(project=p, index=index, compare=parent, tick=tick))
        changed = sample_project(engine, paired)
        after = metrics(changed)
        b = changed["signals"]
        details = response(before, after, a, b, tick, p["lag"])
        if before["violation"]:
            outcome = "persisted" if after["violation"] else "prevented"
        else:
            outcome = "introduced" if after["violation"] else "unnecessary"
    else:
        outcome = "missed" if before["violation"] else "unchanged"
    rig = p["rig"]
    report = dict(
        format=FORMAT,
        rule=rule if at is None else "manual",
        case=p["case"],
        lag_ms=100 * p["lag"],
        before=before,
        after=after,
        decision=decision,
        response=details,
        bound_contains_bias=abs(rig["bias"]) <= rig["uncertainty"],
        outcome=outcome,
        coverage_lost_pct_points=before["coverage_pct"] - after["coverage_pct"],
        qualification_lost=before["qualified"] and not after["qualified"],
    )
    return dict(report=report, original=a, alternative=b, document=paired)


def save(result, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(mkdtemp(dir=out.parent, prefix=".intervention-"))
    try:
        doc = result["document"]
        (tmp / "project.json").write_bytes(data(doc))
        (tmp / "README.txt").write_text(
            README + attribution(doc["project"]["case"]), encoding="utf-8"
        )
        cols = {"time_s": result["original"]["time_s"]}
        for tag in ("original", "alternative"):
            a = result[tag]
            for name in (
                "request",
                "applied",
                "tool",
                "rotor",
                "clearance_mm",
                "guard_overlap",
                "cut_mm3",
                "overrun_mm3",
                "ligament_n",
                "protected_n",
            ):
                cols[tag + "_" + name] = a[name]
            cols[tag + "_tip_z_mm"] = a["tip_mm"][:, 2]
            cols[tag + "_load_n"] = np.linalg.norm(a["force_n"], axis=1)
        with (tmp / "paired.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols.keys())
            writer.writerows(zip(*cols.values(), strict=True))
        files = {p.name: digest(p) for p in sorted(tmp.iterdir())}
        (tmp / "intervention.json").write_bytes(
            data(dict(result["report"], sha256=files))
        )
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


README = """Research simulation only. No hardware or clinical interpretation.
Requests every 100 ms, mechanical records every 2 ms including reset.
The alternative preserves pending actions and requests lift until the horizon.
The trigger sees only the policy observation and proposed motion. The evaluator
scores both full actions against the synthetic precision criteria. An event that
already happened still counts. An unnecessary retraction means no scored event
on either path. The force trigger and scored adverse events are different tests.
No guarantee is inferred for different actions, instruments or anatomy.
See docs/product/research/INTERVENTION.md for fields and units.
"""
