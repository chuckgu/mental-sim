"""Compare both contact solvers on ten practice cases, under the same policies.

python -m scripts.research.dry_check .build/dry-check --run reference
python -m scripts.research.dry_check .build/dry-check --run fast
python -m scripts.research.dry_check .build/dry-check
python -m scripts.research.dry_check .build/dry-check --table
python -m scripts.research.dry_check benchmarks/dry-mechanics.json --table
python -m scripts.research.dry_check .build/dry-check --timing
"""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import sys
import json
from pathlib import Path
import time

import numpy as np

from drillbench.studio import dry, laminotomy as first, laminotomy_four as four
from . import dry_policy, laminotomy_outside

POLICIES = ("force", "follow")


def record(path, case, policy, fast):
    t, cpu = time.perf_counter(), time.process_time()
    env = dry_policy.operate(case, policy, fast=fast)
    times = dict(wall_s=time.perf_counter() - t, cpu_s=time.process_time() - cpu)
    report = dict(env.result(), **times)
    samples = env.machine.tape.trial.samples
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            report=json.dumps(report, allow_nan=False),
            time=samples["time_s"],
            force=samples["force_n"],
            tip=samples["tip_mm"],
            power=samples["power_w"],
        )
    path.with_suffix(".tmp").replace(path)
    print(path.stem, report["verdict"], report["time_s"], times, flush=True)


def compare(a, b):
    """Compare forces at common 2 ms instants including any bisected steps."""
    base, fast = (json.loads(str(v["report"])) for v in (a, b))
    stop = min(v["time_s"] for v in (base, fast))
    at = np.arange(1, 1 + int(stop * 500 + 1e-8)) / 500

    def split(v):
        ticks = np.rint(v["time"][v["time"] <= stop + 1e-10] * 1e6).astype(int)
        return set(map(int, ticks[ticks % 2000 != 0]))

    extra = split(a) ^ split(b)

    def read(v, field):
        return np.array([np.interp(at, v["time"], axis) for axis in v[field].T])

    def gap(field):
        return np.linalg.norm(read(a, field) - read(b, field), axis=0)

    difference = gap("force")
    # A stopped tool may be trapped in the groove. Distinguish those large
    # transient errors from intervals doing work on bone. No clipping.
    cutting = (
        np.maximum(*(np.interp(at, v["time"], v["power"]) for v in (a, b))) > 1.0e-7
    )
    return dict(
        reference=base,
        fast=fast,
        same=all(base[k] == fast[k] for k in ("success", "harm", "verdict")),
        samples=len(at),
        substep_differences=len(extra),
        force_max_n=float(difference.max(initial=0)),
        force_max_powered_n=float(difference[cutting].max(initial=0)),
        force_over_50mn_samples=int(np.sum(difference > first.FORCE_SD_N)),
        tip_max_mm=float(gap("tip").max(initial=0)),
        force_p99_n=float(np.percentile(difference, 99)) if len(at) else 0.0,
        force_max_s=float(at[difference.argmax()]) if len(at) else None,
        force_rms_n=float(np.sqrt(np.mean(difference**2))) if len(at) else 0.0,
        **{
            k: abs(fast[k] - base[k]) if None not in (fast[k], base[k]) else None
            for k in ("peak_n", "removed_mm3", "opened_mm2", "peak_depth_mm", "time_s")
        },
    )


def timing():
    """First 45 simulated seconds of p05.4, counting every observation and decision.

    Initialise the compiler, the stock and the policy separately. process_time
    counts execution on the CPU, not time waiting for other jobs on the host.
    """
    case = dict(laminotomy_outside.practice(four.TASK))["p05.4"]
    with redirect_stdout(sys.stderr):
        start = time.perf_counter()
        env = dry.Dry(case)
        policy = dry_policy.Policy("force")
        obs = env.observe()
        wall, cpu = time.perf_counter(), time.process_time()
        for _ in range(450):
            obs = env.step(policy(obs))
        elapsed, used = time.perf_counter() - wall, time.process_time() - cpu
    if env.time_s != 45.0:
        raise RuntimeError("Expected 450 arm commands on p05.4")
    return dict(
        case="p05.4",
        policy="force",
        simulated_s=env.time_s,
        setup_s=wall - start,
        wall_s=elapsed,
        cpu_s=used,
    )


def table(rows):
    """Differences over the common 500 Hz samples and at the two endpoints."""
    yield "|Case|Policy|Max ΔF (mN)|RMS ΔF (mN)|Δ removed (mm³)|Δ hole (mm²)|Δ depth (mm)|Same verdict|"
    yield "|---|---|---:|---:|---:|---:|---:|---|"
    for r in rows:
        values = (
            r["force_max_n"] * 1000,
            r["force_rms_n"] * 1000,
            r["removed_mm3"],
            r["opened_mm2"],
            r["peak_depth_mm"],
        )
        cells = ["—" if x is None else f"{x:.4g}" for x in values]
        yield (
            "|"
            + "|".join((r["case"], r["policy"], *cells, "yes" if r["same"] else "no"))
            + "|"
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Trial folder, or a saved JSON result with --table"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", choices=("reference", "fast"))
    mode.add_argument("--table", action="store_true")
    mode.add_argument("--timing", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or (args.shards > 1 and not args.run):
        parser.error("Choose a valid shard for a run")
    if args.timing:
        print(json.dumps(timing(), allow_nan=False))
        return
    if args.table and args.folder.is_file():
        print("\n".join(table(json.loads(args.folder.read_text()))))
        return
    args.folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (label, case) in enumerate(laminotomy_outside.practice(four.TASK)):
        if i % args.shards != args.shard:
            continue
        for policy in POLICIES:

            def source(name):
                return args.folder / f"{label}-{policy}-{name}.npz"

            if args.run:
                path = source(args.run)
                if not path.exists():
                    record(path, case, policy, args.run == "fast")
            else:
                with np.load(source("reference")) as a, np.load(source("fast")) as b:
                    rows.append(dict(case=label, policy=policy, **compare(a, b)))
    if rows:
        if args.table:
            print("\n".join(table(rows)))
        else:
            print(json.dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
