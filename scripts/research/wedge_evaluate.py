"""Reproduce the complete paired held-out batch from the pinned public CTs.

The development measurements and cut receipts pin the design *before* the
first evaluation scan is read. Do not query a growing file of test results.
Only the two declared groups exist on this split.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from . import laminar_measure as measure
from . import wedge_report as report
from . import wedge_passes as wp
from . import wedge_sight as sight
from . import wedge_dock as dock
from .wedge_access import prepare
from .wedge_study import ROOT, jobs, run, stamp, windows, controller_stamp, targets

GROUPS = ("nominal", "offset")


def check_design(training, dev):
    """Refuse to combine two versions of the mechanical experiment."""

    def expected(job):
        return (
            report.MULTI
            if job.mode == "flat"
            else {job.mode} | targets(job) | set(wp.variants(job))
        )

    plan = jobs(dev)
    if (
        dev["split"] != "development"
        or training["split"] != "development"
        or training["physics"] != stamp()
        or training["controller"] != controller_stamp()
        or training["passes"] != wp.stamp()
        or training["sight"] != sight.stamp()
        or training["dock"] != dock.stamp()
        or training["windows_sha256"] != report.digest(dev)
        or training["trace_list_sha256"] != report.digest(training["traces"])
        or [r["key"] for r in training["traces"]] != [j.key for j in plan]
        or any(
            set(r["results"]) != expected(j)
            or (r.get("sight") is not None) != dock.eligible(j)
            or (r.get("outer") is not None) != dock.eligible(j)
            for r, j in zip(training["traces"], plan, strict=True)
        )
    ):
        raise ValueError(
            "Use the same revision and full trial list as the development archive"
        )


def cut(data, root, workers):
    if data["split"] != "evaluation" or {j.group for j in jobs(data)} != set(GROUPS):
        raise ValueError("Expected only the paired evaluation conditions")
    prepare(data, root)
    run(data, root, GROUPS, workers)
    wp.run(data, root, workers)
    dock.run(data, root, workers)
    result = report.archive(data, root)
    dest = root / "wedge-evaluation.json"
    dest.with_suffix(".tmp").write_text(report.pack(result) + "\n")
    dest.with_suffix(".tmp").replace(dest)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    training = json.loads(Path("benchmarks/wedge-development.json").read_text())
    check_design(training, windows("development"))

    # Resume only from the local measured split. A checkout may already
    # contain published test summaries. Never use these as the input.
    path = measure.ROOT / "evaluation.json"
    if path.exists():
        data = json.loads(path.read_text())
        if measure.archive("evaluation", data["scans"]) != data:
            raise ValueError("Inconsistent cached evaluation geometry")
    else:
        data = measure.run("evaluation", measure.ROOT, args.workers)
    cut(data, ROOT, args.workers)


if __name__ == "__main__":
    main()
