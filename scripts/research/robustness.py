"""Repeatable control, handpiece and placement stress runs. No performance rank."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from random import Random

import numpy as np

from drillbench.navigation import CASES
from drillbench.studio.core import Runtime, check
from drillbench.studio.instrument import sample_project
from drillbench.studio.rig import Rig, PROGRAMS, ENGINE, inspect_rig

POSITIONS = dict(
    lateral=Rig(base_x=180, base_y=100, base_z=60, yaw=25),
    opposite=Rig(base_x=-210, base_y=140, base_z=-100, yaw=-40),
    extended=Rig(base_x=80, base_y=-160, base_z=30, yaw=10),
    distant=Rig(base_y=-400),
)


def handpiece(code, seed):
    g = Random(1000 * seed + int(code))
    return Rig(
        shape=g.choice(["oval", "ball"]),
        diameter=g.choice([2.2, 3, 3.6, 4.2]),
        tilt_x=g.randint(-4, 4),
        tilt_y=g.randint(-4, 4),
        stiffness=g.choice([0.65, 1, 1.35]),
        resistance=g.choice([0.6, 1, 1.6]),
        feed=g.choice([3.8, 4, 6, 7]),
        probe=g.choice([0.8, 1.9, 2.1]),
        tcp=g.randint(200, 255),
        yaw=g.randint(-25, 25),
        probe_depth=g.choice([0.1, 1.5]),
        margin=g.choice([-1, 0, 0, 1]),
    )


def design():
    jobs = []
    for code in CASES:

        def add(group, name, policy, rig):
            jobs.append(
                dict(
                    id=f"{code}-{group}-{name}",
                    case=code,
                    group=group,
                    policy=policy,
                    rig=rig.data(),
                )
            )

        for policy in PROGRAMS:
            add("nominal", policy, policy, Rig())
        for seed in range(1, 6):
            add("tool", seed, "rig_access", handpiece(code, seed))
        for name, rig in POSITIONS.items():
            add("base", name, "rig_access", rig)
    return jobs


@lru_cache(maxsize=1)
def runtime():
    return Runtime()


def execute(job):
    engine = runtime()
    r = Rig.from_json(job["rig"])
    code = job["case"]
    config = inspect_rig(engine.lab, code, r)
    data = dict(**job, reason=config["reason"], runs=[])
    if config["status"] != "ok":
        check(bool(data["reason"]))
        return data
    data.update(ik_error_mm=config["ik_error"], ik_margin_deg=config["joint_margin"])
    for lag in [0, 1]:
        p = engine.open(code, job["policy"], lag, rig=r)
        doc = dict(project=p, tick=105, index=0, compare=0)
        audit = sample_project(engine, doc)
        scores = audit["score"]
        a, signals = audit["summary"], audit["signals"]
        check(abs(a["max_tracking_mm"] - scores["max_error"]) < 1e-9)
        check(a["samples"] == 5251)
        contacts = audit["overlaps"]
        check(len(contacts) == a["guard_overlap_samples"])
        loads = signals["protected_n"] > 0
        data["runs"].append(
            dict(
                lag_ms=lag * 100,
                digest=p["paths"][0]["digest"],
                coverage_pct=scores["coverage"],
                spill_mm3=scores["spill"],
                peak_n=a["peak_n"],
                peak_s=a["peak_time_s"],
                tracking_mm=a["max_tracking_mm"],
                tracking_s=float(signals["time_s"][np.argmax(signals["tracking_mm"])]),
                joint_margin_deg=scores["joint_margin"],
                torque_fraction=scores["peak_effort"],
                limited_ticks=scores["limit_ticks"],
                blocked=scores["blocked"],
                protected_n=a["peak_protected_n"],
                protected_tools=np.unique(signals["tool"][loads]).tolist(),
                peak_protected_s=float(
                    signals["time_s"][np.argmax(signals["protected_n"])]
                )
                if loads.any()
                else None,
                first_crossing_s=a["first_crossing_s"],
                min_clearance_mm=a["min_tool_clearance_mm"],
                overlap=a["guard_overlap_samples"],
                first_overlap_s=a["first_overlap_s"],
                overlap_observed_10hz=int(signals["guard_overlap"][::50].sum()),
                overlap_sources=dict(Counter(c["source"] for c in contacts)),
                overlap_tools=dict(Counter(c["tool"] for c in contacts)),
                overlap_actions=dict(Counter(c["applied"] for c in contacts)),
                commanded_overlap_samples=sum(c["commanded"] for c in contacts),
                max_balance=scores["max_balance"],
            )
        )
    return data


def summarize(data):
    check(all(len(row["runs"]) == (0 if row["reason"] else 2) for row in data))
    rows = [dict(id=row["id"], **run) for row in data for run in row["runs"]]
    maximum = {}
    for key in ["peak_n", "tracking_mm", "torque_fraction", "max_balance"]:
        if rows:
            worst = max(rows, key=lambda r: r[key])
            maximum[key] = dict(
                id=worst["id"],
                lag_ms=worst["lag_ms"],
                value=worst[key],
                p95=float(np.percentile([r[key] for r in rows], 95)),
            )
    return dict(
        scheduled=len(data) * 2,
        completed=len(rows),
        rejected=len(data) * 2 - len(rows),
        rejection_pairs=dict(Counter(r["reason"] for r in data if r["reason"])),
        plane_crossings=sum(r["first_crossing_s"] is not None for r in rows),
        spills=sum(r["spill_mm3"] > 0 for r in rows),
        overlaps=sum(r["overlap"] > 0 for r in rows),
        overlaps_observed_10hz=sum(r["overlap_observed_10hz"] > 0 for r in rows),
        overlap_samples=sum(r["overlap"] for r in rows),
        commanded_overlap_samples=sum(r["commanded_overlap_samples"] for r in rows),
        protected_contacts=sum(r["protected_n"] > 0 for r in rows),
        blocked_during_run=sum(r["blocked"] > 0 for r in rows),
        torque_saturation=sum(r["limited_ticks"] > 0 for r in rows),
        maximum=maximum,
    )


def report(workers):
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(execute, design()))
    return dict(
        engine=ENGINE,
        sampling_hz=500,
        all=summarize(data),
        groups={
            k: summarize([d for d in data if d["group"] == k])
            for k in ("nominal", "tool", "base")
        },
        pairs=data,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    parser.add_argument(
        "--rig", help="Emit only the rig.json for the specified pair ID"
    )
    args = parser.parse_args()
    if args.rig:
        rigs = {d["id"]: d["rig"] for d in design()}
        if args.rig not in rigs:
            parser.error("Unknown pair ID")
        result = rigs[args.rig]
    else:
        result = report(args.workers)
    print(json.dumps(result, indent=2, allow_nan=False))
