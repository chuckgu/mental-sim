"""Run all /3 controls, checking pair consistency before producing any means.

CUDA required for practical runtimes. Partial shards remain local. All
successful and collision-terminated trials are retained in the final file.
"""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
from time import perf_counter

from drillbench.studio.wet import Experiment, irrigate, ACCESS_TASK, MIXED
from .wash_series import (
    design,
    layout,
    profile,
    checkpoint,
    PATHS,
    GRIDS,
    PHASES,
    additions,
)
from .wash_recovery import check_samples
from .wash_runner import paired, single


def _missing():
    raise ValueError("Incomplete clocks")


def _read(folder, version, case):
    r = checkpoint(folder, version, case, _missing)
    if (
        r["engine"] != MIXED
        or r["task"] != ACCESS_TASK
        or r["optics"] != version["optics"]
        or r["censored"] != (r["recovery_s"] is None)
        or r["censored_q1"] != (r["recovery_s_q1"] is None)
        or max(
            r["max_flow_relative"],
            r["max_material_relative"],
            r["water_ml"]["relative"],
        )
        > 1.0e-6
        or r["failure"] not in ("tool_collision", None)
        or r["failure"]
        and (not r["censored"] or not r["censored_q1"])
    ):
        raise ValueError(f"Inconsistent trial {case.label}")
    check_samples(r)
    del r["samples_10hz"]
    return r


def _repeat(case, tape, row):
    trials = [single(case, tape, verify=True) for _ in range(2)]
    if (
        any(t["history"] != row["history"] for t in trials)
        or trials[0]["trace_digest"] != trials[1]["trace_digest"]
    ):
        raise RuntimeError("Independent GPU repeat disagreed with trajectory")
    return dict(
        case=asdict(case),
        history=row["history"],
        checks=[
            dict(device_digest=t["trace_digest"], wall_s=t["wall_s"]) for t in trials
        ],
    )


def _write(filename, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with filename.open("x") as f:
        f.write(text)


def build(work, version, group):
    rows = {k: _read(work, version, k) for k in design(group)}
    for k in additions(rows, group):
        rows[k] = _read(work, version, k)
    data = layout(group, rows)
    repeats = []
    if group == "controls":
        for c in design(group):
            if c.choice == "inside" and c.withdraw and not c.phase:
                r = json.loads((work / ("repeat-" + c.label + ".json")).read_text())
                if (
                    r["profile"] != version
                    or r["case"] != asdict(c)
                    or r["history"] != rows[c]["history"]
                    or len(r["checks"]) != 2
                    or len({trial["device_digest"] for trial in r["checks"]}) != 1
                ):
                    raise RuntimeError("Missing paired GPU repeat")
                del r["profile"]
                repeats.append(r)
    return dict(profile=version, **data, independent_repeat=repeats)


def compute(work, version, groups, grids, phases, paths, *, direct=False, repeat=False):
    fixtures = {}

    def tape(path, lift):
        key = (path, lift)
        if key not in fixtures:
            case = Experiment(width=0.0 if path == "narrow" else 3.0)
            fixtures[key] = irrigate(case, withdraw=lift, capture=False)
        return fixtures[key]

    for group in groups:
        batches = {}
        for c in design(group):
            if c.path not in paths or c.n not in grids or c.phase not in phases:
                continue
            if group == "controls" and not direct:
                policy = "portal" if c.choice == "inside" else c.choice
                key = (c.n, c.phase, c.path, policy)
            else:
                key = c.label
            batches.setdefault(key, []).append(c)
        for j, cases in enumerate(batches.values(), 1):
            if all((work / (c.label + ".json")).exists() for c in cases):
                for c in cases:
                    _read(work, version, c)
                continue
            started = perf_counter()
            first = cases[0]
            print(group, j, len(batches), "start", first.label, flush=True)
            if len(cases) == 1:
                result = {first: single(first, tape(first.path, first.withdraw))}
            else:
                result = paired(
                    cases, {lift: tape(first.path, lift) for lift in (True, False)}
                )
            for c, row in result.items():
                check_samples(row)
                saved = checkpoint(work, version, c, lambda: row)
                if saved["history"] != row["history"]:
                    raise RuntimeError(f"Resumed trial changed at {c.label}")
            print(
                group,
                j,
                len(batches),
                "done",
                first.label,
                len(cases),
                round(perf_counter() - started, 2),
                flush=True,
            )
        # Only after all first-pass shards exist. A second pass cannot
        # select further trials, and does not look at success or cost.
        primary = list(design(group))
        if group != "grid" and all(
            (work / (c.label + ".json")).exists() for c in primary
        ):
            complete = {c: _read(work, version, c) for c in primary}
            proposed = additions(complete, group)
            print(group, "primary", len(primary), "extra", len(proposed), flush=True)
            for j, c in enumerate(proposed, 1):
                start = perf_counter()
                if not (work / (c.label + ".json")).exists():
                    print(
                        group,
                        "additional",
                        j,
                        len(proposed),
                        "start",
                        c.label,
                        flush=True,
                    )
                    # Conditional on this exact cell. No synthetic counterpart
                    # is counted for an unselected policy or withdrawal arm.
                    checkpoint(
                        work, version, c, lambda: single(c, tape(c.path, c.withdraw))
                    )
                _read(work, version, c)
                print(
                    group,
                    "additional",
                    j,
                    len(proposed),
                    "done",
                    c.label,
                    round(perf_counter() - start, 2),
                    flush=True,
                )
    if repeat and "controls" in groups:
        for c in design("controls"):
            if not (
                c.choice == "inside"
                and c.withdraw
                and c.phase == 0
                and c.n in grids
                and c.path in paths
            ):
                continue
            filename = work / ("repeat-" + c.label + ".json")
            if filename.exists():
                continue
            row = _read(work, version, c)
            result = _repeat(c, tape(c.path, c.withdraw), row)
            _write(filename, dict(profile=version, **result))
            print("repeat", c.label, "ok", flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument(
        "--groups",
        nargs="+",
        choices=("controls", "grid", "time", "release"),
        default=["controls"],
    )
    p.add_argument("--grids", nargs="+", type=int, choices=GRIDS, default=GRIDS)
    p.add_argument("--phases", nargs="+", type=int, choices=PHASES, default=PHASES)
    p.add_argument("--paths", nargs="+", choices=PATHS, default=PATHS)
    p.add_argument("--independent", action="store_true", help="No shared history")
    p.add_argument(
        "--repeat",
        action="store_true",
        help="Check precomputed inside results twice at phase zero",
    )
    p.add_argument("--out", type=Path, help="Collect one complete study")
    args = p.parse_args()
    version = profile()
    if args.out:
        if len(args.groups) != 1:
            p.error("One group per dataset")
        _write(args.out, build(args.work, version, args.groups[0]))
        return
    args.work.mkdir(parents=True, exist_ok=True)
    compute(
        args.work,
        version,
        args.groups,
        args.grids,
        args.phases,
        args.paths,
        direct=args.independent,
        repeat=args.repeat,
    )


if __name__ == "__main__":
    main()
