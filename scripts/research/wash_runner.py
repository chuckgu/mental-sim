"""Execute /3, sharing only identical mechanical histories and commands.

The control observations are immutable. The caller may also run every arm
independently to check the branched results, including bitwise GPU repeats.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from drillbench.studio.lavage import (
    Lavage,
    controller,
    evaluate,
    _measurement,
    _summary,
)
from drillbench.studio.wet_variation import VARIATIONS, vary

from .wash_series import timing
from .wash_branch import branch


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def packet(s, trace, tape):
    """Retain the two materials, occlusion, censored endpoints and cost."""
    a, b = s["mineral_mm3"], s["marrow_mm3"]
    v = a["released"] + b["released"]
    d = s["packing"]
    i = next(
        (j for j, r in enumerate(trace) if r["tick"] >= tape.wash_tick), len(trace) - 1
    )
    if s["tool_collision"] and (not s["censored"] or s["recovery_s"] is not None):
        raise RuntimeError("Credited recovery after collision")
    if (
        max(
            s["max_flow_relative"],
            s["max_material_relative"],
            s["water_ml"]["relative"],
        )
        > 1.0e-6
    ):
        raise RuntimeError("Fluid or particle ledger mismatch")
    # Exclude host timing and the optionally collected device fingerprint
    # when cross-checking one independently evaluated trajectory.
    exact = {k: val for k, val in s.items() if k not in ("wall_s", "trace_digest")}
    row = {
        k: s[k]
        for k in (
            "engine",
            "optics",
            "roof_mm3",
            "roof_mineral_mm3",
            "roof_marrow_mm3",
            "max_roof_mm3",
            "task",
            "packets",
            "half_seed",
            "time_s",
            "wall_s",
            "cleared_s",
            "after_clear_s",
            "recovery_s",
            "off_s",
            "wash_start_s",
            "after_clear_s_q1",
            "recovery_s_q1",
            "half_after_clear_s_q1",
            "half_recovery_s_q1",
            "censored_q1",
            "end_floor_visible_q1",
            "half_end_floor_visible_q1",
            "mean_transmission_q1",
            "half_mean_transmission_q1",
            "censored",
            "half_after_clear_s",
            "half_recovery_s",
            "through_s",
            "failure",
            "failure_s",
            "travel_mm",
            "contacts",
            "contact_s",
            "occluded_s",
            "active_s",
            "max_flow_relative",
            "max_material_relative",
            "mineral_mm3",
            "marrow_mm3",
            "water_ml",
            "mineral_on_stock_mm3",
            "mineral_on_tool_mm3",
            "mean_transmission",
            "half_mean_transmission",
            "end_transmission",
            "half_end_transmission",
            "end_floor_open",
            "end_floor_transmission",
            "end_floor_haze",
            "end_floor_cover",
            "end_floor_visible",
            "half_end_floor_visible",
            "floor_rays",
            "half_difference_pp",
        )
    }
    t = np.array([x["time_s"] for x in trace[: i + 1]])
    for name in ("", "half_"):
        for suffix in ("", "_q1"):
            column = name + "transmission" + suffix
            row[name + "cut_transmission" + suffix] = (
                float(np.trapezoid([x[column] for x in trace[: i + 1]], t) / t[-1])
                if t[-1] > 0
                else None
            )
    return dict(
        **row,
        # The complete 10 Hz series stays in the local checkpoint. The public
        # table carries its digest, integrated metrics and endpoints only.
        samples_10hz=trace,
        series_digest=digest(trace),
        history=digest([trace, exact]),
        prefix=digest(trace[: i + 1]),
        floor_mm3=s["mineral_on_floor_mm3"],
        aspirated=a["aspirated"] / a["released"] if a["released"] else None,
        corrections=d["displaced_mm3"] / v if v else None,
        peak_fill=d["max_fill"],
        wall_per_sim_s=s["wall_s"] / s["time_s"],
    )


def single(case, tape, verify=False):
    source = work = None
    if case.variation != "base":
        source, work = vary(tape.trial, VARIATIONS[case.variation])
    run = evaluate(
        tape,
        controller(case.choice),
        source=source,
        resolution=timing(case),
        verify=verify,
    )
    row = packet(run.summary, run.trace, tape)
    if work is not None:
        row["work"] = work
    if verify:
        row["trace_digest"] = run.summary["trace_digest"]
    return row


def _observe(sim):
    return _measurement(sim, sim.bath.state())


def _end(sim, trace, choices, elapsed):
    """Issue each command on the common prefix, then fork before divergence."""
    start = perf_counter()
    while not sim.done:
        groups = defaultdict(dict)
        for key, query in choices.items():
            groups[query(sim.observe())][key] = query
        if len(groups) > 1:
            joint = elapsed + perf_counter() - start
            out = {}
            for i, (action, controllers) in enumerate(groups.items()):
                before = perf_counter()
                clone = sim if i == len(groups) - 1 else branch(sim, sim.bath.tape)
                clone.step(action)
                trail = trace + [_observe(clone)]
                out.update(
                    _end(clone, trail, controllers, joint + perf_counter() - before)
                )
            return out
        sim.step(next(iter(groups)))
        trace.append(_observe(sim))
    summary = _summary(sim, trace, elapsed + perf_counter() - start)
    row = packet(summary, trace, sim.bath.tape)
    return {key: row for key in choices}


def paired(cases, tapes):
    """At most two policies per cut. Set up both mechanical tails independently."""
    case = cases[0]
    if any(
        timing(c) != timing(case) or c.variation != "base" or c.path != case.path
        for c in cases
    ):
        raise ValueError("Incompatible timing or source")
    names = sorted({c.choice for c in cases})
    if len(names) > 1 and names != ["inside", "portal"]:
        raise ValueError("Different initial commands")
    if set(cases) != {
        replace(case, withdraw=w, choice=n) for w in (False, True) for n in names
    }:
        raise ValueError("Expected both withdrawal settings")
    begin = perf_counter()
    sim = Lavage(tapes[True], resolution=timing(case))
    trace = [_observe(sim)]
    policies = {name: controller(name) for name in names}
    wash = sim.bath.times[tapes[True].wash_tick]
    while not sim.done and sim.bath.elapsed_us < wash:
        actions = {get(sim.observe()) for get in policies.values()}
        if len(actions) != 1:
            raise RuntimeError("Divergent command before withdrawal")
        sim.step(actions.pop())
        trace.append(_observe(sim))
    trace[0]["action"] = trace[1]["action"]
    if sim.done:
        # A failed arm stays in the denominator. Use each requested tape to
        # generate its own record, including early-collision status.
        return {c: single(c, tapes[c.withdraw]) for c in cases}
    if sim.bath.elapsed_us != wash:
        raise ValueError("Need a control sample at wash start")
    shared = perf_counter() - begin
    out = {}
    for lift in (False, True):
        t = perf_counter()
        dst = sim if lift else branch(sim, tapes[False])
        forks = {
            replace(case, choice=name, withdraw=lift): deepcopy(f)
            for name, f in policies.items()
        }
        out.update(_end(dst, trace.copy(), forks, shared + perf_counter() - t))
    if len({r["prefix"] for r in out.values()}) != 1:
        raise RuntimeError("Divergent pre-wash state")
    return out
