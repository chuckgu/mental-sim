"""Replay all feasible varied-tool requests with four stock stiffness densities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from drillbench.studio.contact import compare, DENSITIES, FORMAT
from drillbench.studio.core import check
from drillbench.studio.instrument import sample_project
from drillbench.studio.rig import Rig
from scripts.research.robustness import runtime

SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/robustness.json"
LEVELS = (0.0, *DENSITIES)


def evaluate(job):
    trial, row = job
    engine = runtime()
    case = trial["case"]
    p = engine.open(
        case, trial["policy"], row["lag_ms"] // 100, rig=Rig.from_json(trial["rig"])
    )
    doc = dict(project=p, tick=0, index=0, compare=0)
    check(p["paths"][0]["digest"] == row["digest"])
    base = sample_project(engine, doc)
    check(base["summary"]["guard_overlap_samples"] == row["overlap"])
    reports = [compare(engine, doc, k, baseline=base)["report"] for k in LEVELS]
    check(all(r["reference"] == reports[0]["reference"] for r in reports))
    if not row["overlap"]:
        check(all(r["alternative"] == r["reference"] for r in reports))
    return dict(
        id=trial["id"],
        lag_ms=row["lag_ms"],
        reference=reports[0]["reference"],
        studies=[
            {
                k: v
                for k, v in r.items()
                if k not in ("reference", "engine", "format", "case", "lag_ms")
            }
            for r in reports
        ]
        if row["overlap"]
        else [],
    )


def summarize(items, i):
    affected = [d for d in items if d["studies"]]
    pairs = [(t["reference"], t["studies"][i]) for t in affected]
    rows = [b for a, b in pairs]
    return dict(
        density_n_mm4=LEVELS[i],
        computed=len(items),
        controls=len(items) - len(pairs),
        changed_paths=sum(a["digest"] != b["alternative"]["digest"] for a, b in pairs),
        changed_cut=sum(a["cut_mm3"] != b["alternative"]["cut_mm3"] for a, b in pairs),
        changed_spill=sum(
            a["spill_mm3"] != b["alternative"]["spill_mm3"] for a, b in pairs
        ),
        changed_protected_load=sum(
            a["peak_protected_n"] != b["alternative"]["peak_protected_n"]
            for a, b in pairs
        ),
        changed_applied=sum(b["applied_mismatches"] > 0 for b in rows),
        guard_samples=sum(b["alternative"]["guard_samples"] for b in rows),
        more_guard_samples=sum(
            a["guard_samples"] < b["alternative"]["guard_samples"] for a, b in pairs
        ),
        peak_depth_mm=max(b["peak_penalty_depth_mm"] for b in rows),
        peak_n=max(b["peak_contact_n"] for b in rows),
        peak_nm=max(b["peak_contact_moment_nm"] for b in rows),
        max_tip_delta_mm=max(b["peak_tip_delta_mm"] for b in rows),
        max_cut_delta_mm3=max(
            abs(a["cut_mm3"] - b["alternative"]["cut_mm3"]) for a, b in pairs
        ),
        max_spill_delta_mm3=max(
            abs(a["spill_mm3"] - b["alternative"]["spill_mm3"]) for a, b in pairs
        ),
        saturated=sum(b["alternative"]["limit_ticks"] > 0 for b in rows),
    )


def report(workers):
    src = json.loads(SOURCE.read_bytes())
    jobs = [(j, r) for j in src["pairs"] if j["group"] == "tool" for r in j["runs"]]
    check(len(jobs) == src["groups"]["tool"]["completed"])
    with ProcessPoolExecutor(workers) as pool:
        items = list(pool.map(evaluate, jobs))
    return dict(
        format=FORMAT,
        engine=src["engine"],
        input="robustness.json",
        scheduled=src["groups"]["tool"]["scheduled"],
        blocked=src["groups"]["tool"]["rejected"],
        comparisons=len(jobs) * len(LEVELS),
        summary=[summarize(items, i) for i in range(len(LEVELS))],
        trials=items,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    print(json.dumps(report(parser.parse_args().workers), indent=2, allow_nan=False))
