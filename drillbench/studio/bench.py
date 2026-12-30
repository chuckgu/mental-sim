"""Re-evaluate Studio projects or generate the fixed L4 regression suite."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

from ..atlas import BASE
from ..atlas.env import MAX_STEPS
from ..navigation import CASES, DEVELOPMENT
from .core import ENGINE, TASK, Runtime, check, integer, score

OUTPUT = BASE / "runs/studio"
PROGRAMS = ("fine_stop", "exchange")


def report(engine, project, index, compare, tick):
    paths = engine.validate(project)
    check(integer(index, 0, len(paths) - 1) and integer(compare, 0, len(paths) - 1))
    check(integer(tick, 0, MAX_STEPS))
    frame = engine.lab.get(project["case"]).b.meta["fixture_to_ras"]
    return dict(
        project=project,
        index=index,
        compare=compare,
        tick=tick,
        fixture_to_ras=frame,
        scores=[score(rows) for rows in paths],
        traces=paths,
    )


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def run_case(case):
    engine = Runtime()
    rows = []
    for policy in PROGRAMS:
        for lag in (0, 1):
            project = engine.open(case, policy, lag)
            metrics = score(engine.trace(project, 0))
            name = f"{case}-{policy}-{lag * 100}.json"
            write(
                OUTPUT / "projects" / name,
                dict(project=project, index=0, compare=0, tick=MAX_STEPS),
            )
            rows.append(
                dict(
                    case=case,
                    split="development" if case in DEVELOPMENT else "evaluation",
                    policy=policy,
                    lag_ms=lag * 100,
                    project=name,
                    digest=project["paths"][0]["digest"],
                    **metrics,
                )
            )
            if case == "005" and policy == "exchange" and lag == 0:
                fork = engine.fork(project, 0, 30, 10, "lift")
                write(
                    OUTPUT / "example.json",
                    dict(project=fork, index=1, compare=0, tick=40),
                )
                write(OUTPUT / "example-results.json", report(engine, fork, 1, 0, 40))
    return rows


def suite():
    (OUTPUT / "projects").mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in pool.map(run_case, CASES):
            rows.extend(group)
    with (OUTPUT / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for split in ("development", "evaluation"):
        for policy in PROGRAMS:
            for lag in (0, 100):
                items = [
                    r
                    for r in rows
                    if (r["split"], r["policy"], r["lag_ms"]) == (split, policy, lag)
                ]
                groups.append(
                    dict(
                        split=split,
                        policy=policy,
                        lag_ms=lag,
                        n=len(items),
                        complete=sum(r["complete"] for r in items),
                        spill_cases=sum(r["spill"] > 0 for r in items),
                        mean_leak=sum(r["leak"] for r in items) / len(items),
                    )
                )
    summary = dict(
        engine=ENGINE, task=TASK, ct_count=len(CASES), episodes=len(rows), groups=groups
    )
    write(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replay", type=Path, help="Recompute a saved Studio project and print scores"
    )
    args = parser.parse_args()
    if args.replay:
        f = json.loads(args.replay.read_text())
        result = report(Runtime(), f["project"], f["index"], f["compare"], f["tick"])
        print(json.dumps(result["scores"], allow_nan=False, indent=2))
    else:
        suite()


if __name__ == "__main__":
    main()
