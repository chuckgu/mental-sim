"""Observe inter-host drift without changing reference files or scoring tolerances."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from drillbench.atlas.env import MAX_STEPS
from drillbench.spine.arm import DT
from drillbench.studio.competition import (
    PROTOCOLS,
    baselines,
    clean,
    leaderboard,
    tasks,
    violation,
)
from drillbench.studio.core import Runtime, check, evidence, score
from drillbench.studio.instrument import COUNT, sample_project
from drillbench.studio.references import references
from drillbench.studio.rig import ENGINE
from drillbench.studio.workers import worker_map

SHAPES = {
    "clearance_mm": (COUNT,),
    "guard_overlap": (COUNT,),
    "tip_mm": (COUNT, 3),
    "force_n": (COUNT, 3),
    "cut_mm3": (COUNT,),
    "torque_nm": (COUNT, 6),
}


def name(key, study, row):
    return key + "_" + study["spec"]["baseline"] + "_" + row["trial"]


def controls(key):
    items = references(key)
    check([s["spec"]["baseline"] for s in items] == list(baselines(key)))
    check(all(s["errors"] == 0 for s in items))
    return items


def metrics(rows, signals):
    result = score(rows)
    if signals is not None:
        for key, shape in SHAPES.items():
            data = signals[key]
            check(
                data.shape == shape
                and data.dtype == (bool if key == "guard_overlap" else np.float64)
            )
            check(np.isfinite(data).all())
        gap = signals["clearance_mm"]
        hit = signals["guard_overlap"]
        crossings = np.flatnonzero(gap < 0)
        overlap = np.flatnonzero(hit)
        result.update(
            sample_hz=round(1 / DT),
            min_tool_clearance_mm=float(gap.min()),
            first_crossing_s=float(crossings[0] * DT) if crossings.size else None,
            crossing_samples=len(crossings),
            guard_overlap_samples=len(overlap),
            first_overlap_s=float(overlap[0] * DT) if overlap.size else None,
            mechanics_digest=evidence([gap.tolist(), hit.tolist()]),
        )
        result["qualified"] = clean(result)
    return result


def capture_study(job):
    folder, key, study = job
    engine = Runtime()
    for row in study["results"]:
        project = engine.rerun(row["project"])
        rows = engine.trace(project, 0)
        stem = name(key, study, row)
        signals = None
        if key == "precision":
            doc = dict(project=project, index=0, compare=0, tick=MAX_STEPS)
            samples = sample_project(engine, doc)["signals"]
            signals = {k: samples[k] for k in SHAPES}
            np.savez_compressed(folder / (stem + ".npz"), **signals)
        payload = dict(project=project, rows=rows, score=metrics(rows, signals))
        (folder / (stem + ".json")).write_text(
            json.dumps(payload, allow_nan=False, separators=(",", ":"))
        )
    return len(study["results"])


def validate(trial, template, signals=None):
    rows = trial["rows"]
    check(
        len(rows) == MAX_STEPS + 1
        and [r["step"] for r in rows] == list(range(MAX_STEPS + 1))
    )
    expected = dict(template, paths=[dict(digest=evidence(rows))])
    check(evidence(trial["project"]) == evidence(expected))
    check(evidence(trial["score"]) == evidence(metrics(rows, signals)))


def compare_rows(left, right, deltas):
    different = 0
    for a, b in zip(left, right, strict=True):
        check(a.keys() == b.keys())
        changed = False
        for key, x in a.items():
            y = b[key]
            if key == "mechanics_digest":
                continue
            if type(x) is float and type(y) is float:
                deltas[key] = max(deltas.get(key, 0.0), abs(x - y))
            elif type(x) is not type(y) or x != y:
                changed = True
        different += changed
    return different


def compare_signals(a, b, deltas):
    check(a.keys() == b.keys())
    for key, x in a.items():
        y = b[key]
        check(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all())
        if key != "guard_overlap":
            deltas[key] = max(deltas.get(key, 0.0), float(np.max(np.abs(x - y))))
    crossings = np.count_nonzero((a["clearance_mm"] < 0) != (b["clearance_mm"] < 0))
    hits = np.count_nonzero(a["guard_overlap"] != b["guard_overlap"])
    return int(crossings), int(hits)


def records(folder):
    files = list(folder.rglob("*.json"))
    index = {file.stem: file for file in files}
    check(len(index) == len(files))
    return index


def load(file, template, mechanical):
    trial = json.loads(file.read_bytes())
    signals = None
    if mechanical:
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as data:
            check(set(data) == set(SHAPES))
            signals = dict(data)
    validate(trial, template, signals)
    return trial, signals


def rankings(studies, key):
    rows = leaderboard(studies, key)
    fields = (
        "agent",
        "rank",
        "success",
        "adverse",
        "complete",
        "errors",
        "abandoned",
        "blocked",
        "plane_crossings",
        "alarm",
        "mean_coverage",
        "score",
    )
    check(len(rows) == len(studies))
    return [{field: r[field] for field in fields} for r in rows]


def compare(a, b, source, target):
    left, right = records(a), records(b)
    check(left.keys() == right.keys())
    report = dict(
        engine=ENGINE,
        source=source,
        target=target,
        tracks={},
        max_abs_10hz={},
        max_abs_scores={},
        max_abs_500hz={},
    )
    for key in PROTOCOLS:
        baseline = controls(key)
        measured = deepcopy(baseline)
        counts = Counter()
        for study in measured:
            for row, task in zip(study["results"], tasks(study["spec"]), strict=True):
                check(row["trial"] == task["trial"])
                label = name(key, study, row)
                x, u = load(left.pop(label), row["project"], key == "precision")
                y, v = load(right.pop(label), row["project"], key == "precision")
                # Do not let a different experiment silently replace the reference.
                check(evidence(x["project"]) == evidence(row["project"]))
                check(evidence(x["score"]) == evidence(row["score"]))
                counts["trials"] += 1
                counts["matching_trace_digests"] += x["project"] == y["project"]
                counts["decisions"] += MAX_STEPS
                counts["different_requests"] += sum(
                    i["request"] != j["request"]
                    for i, j in zip(x["rows"], y["rows"], strict=True)
                )
                counts["different_commands"] += sum(
                    i["command"] != j["command"]
                    for i, j in zip(x["rows"], y["rows"], strict=True)
                )
                counts["different_discrete_rows"] += compare_rows(
                    x["rows"], y["rows"], report["max_abs_10hz"]
                )
                counts["different_discrete_scores"] += compare_rows(
                    [x["score"]], [y["score"]], report["max_abs_scores"]
                )
                for f in (clean, violation):
                    counts["different_" + f.__name__] += f(x["score"]) != f(y["score"])
                if u is not None:
                    cross, hit = compare_signals(u, v, report["max_abs_500hz"])
                    counts["mechanical_samples"] += COUNT
                    counts["different_crossings"] += cross
                    counts["different_overlaps"] += hit
                    counts["matching_mechanics_digests"] += (
                        x["score"]["mechanics_digest"] == y["score"]["mechanics_digest"]
                    )
                row.update(project=y["project"], score=y["score"])
        before, after = rankings(baseline, key), rankings(measured, key)
        report["tracks"][key] = dict(
            fingerprint=baseline[0]["spec"]["fingerprint"],
            counts=counts,
            standings_match=before == after,
            standings=after,
        )
    check(not left and not right)
    report["totals"] = {
        k: sum(t["counts"].get(k, 0) for t in report["tracks"].values())
        for k in sorted({k for t in report["tracks"].values() for k in t["counts"]})
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    compare_args = commands.add_parser("compare")
    compare_args.add_argument("reference", type=Path)
    compare_args.add_argument("other", type=Path)
    compare_args.add_argument("--source", required=True)
    compare_args.add_argument("--target", required=True)
    compare_args.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "capture":
        args.out.mkdir(parents=True, exist_ok=False)
        jobs = [(args.out, k, s) for k in PROTOCOLS for s in controls(k)]
        with worker_map(args.workers) as apply:
            print(sum(apply(capture_study, jobs)), "trials")
    else:
        report = compare(args.reference, args.other, args.source, args.target)
        with args.out.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(report["totals"])
        if any(
            v for k, v in report["totals"].items() if k.startswith("different_")
        ) or not all(r["standings_match"] for r in report["tracks"].values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
