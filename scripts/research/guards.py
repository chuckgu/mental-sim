"""Run every corner of the stated nominal envelope and two overload controls."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import argparse
import json
import sys

import numpy as np

from drillbench.studio.fluted import EDGES, RATIOS
from drillbench.studio.lamina import Experiment, PRESETS
from drillbench.studio.sweep import simulate


def cases():
    runs = {key: PRESETS[key] for key in ("forced", "locked")}
    for rpm in (60000, 80000):
        runs["thin-" + str(rpm)] = Experiment(increment=0.5, feed=2.0, rpm=rpm)
    for n, (layer, feed, rpm, z, k) in enumerate(
        product((0.3, 1.0), (0.5, 3.0), (60000, 80000), EDGES, RATIOS)
    ):
        runs[f"corner-{n + 1:03d}"] = Experiment(
            increment=layer, feed=feed, rpm=rpm, edges=z, normal_ratio=k
        )
    for n, (z, k) in enumerate(product(EDGES, RATIOS)):
        runs[f"interior-{n + 1:02d}"] = Experiment(edges=z, normal_ratio=k)
    return runs


def one(case):
    result = dict(
        layer_mm=case.layer_mm,
        feed_mm_s=case.feed,
        rpm=case.rpm,
        z=case.edges,
        k=case.normal_ratio,
    )
    try:
        trial = simulate(case, capture=False)
        s = trial.samples
        entry = s["alarm_n"] == trial.summary["entry_alarm_n"]

        def peak(mask):
            return float(s["load_n"][mask].max(initial=0.0))

        result.update(
            peak_entry_n=peak(entry),
            peak_sweep_n=peak(~entry),
            min_margin_n=float(np.min(s["alarm_n"] - s["load_n"])),
            **{
                k: trial.summary[k]
                for k in (
                    "alarm_n",
                    "entry_alarm_n",
                    "alarm_s",
                    "slowed_s",
                    "held_s",
                    "path_complete",
                    "through_s",
                    "elapsed_s",
                    "refined_steps",
                )
            },
        )
    except (ValueError, RuntimeError, ArithmeticError) as e:
        result["error"] = str(e)
    return result


def report(workers):
    runs = cases()
    done = {}
    # Longest traces first, without altering the order of the report.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queue = sorted(runs, key=lambda k: -runs[k].passes / runs[k].feed)
        tasks = {pool.submit(one, runs[k]): k for k in queue}
        for future in as_completed(tasks):
            name = tasks[future]
            r = done[name] = future.result()
            print(
                len(done),
                name,
                r.get("alarm_s"),
                r.get("min_margin_n"),
                r.get("error", ""),
                file=sys.stderr,
                flush=True,
            )
    failed = []
    for k, r in done.items():
        if (
            "error" in r
            or (k in ("forced", "locked")) != (r.get("alarm_s", 0) > 0)
            or (k not in ("forced", "locked") and not r["path_complete"])
        ):
            failed.append(k)
    return dict(failed=sorted(failed), tests={k: done[k] for k in runs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=8)
    summary = report(cli.parse_args().workers)
    print(json.dumps(summary, allow_nan=False, indent=2))
    if summary["failed"]:
        sys.exit(1)
