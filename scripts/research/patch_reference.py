"""Newton reference curves on meshes transferred from the isolated spring fixtures."""

import argparse
from dataclasses import replace, asdict
import json
from pathlib import Path

import numpy as np

from .indentation import Elastic
from .newton_vbd import Protocol, solve
from .tissue_mesh import load

NAMES = ("dura", "nerve", "ligament", "muscle")
PROTOCOL = "drillbench.tissue-indentation/1"


def protocols(group):
    base = Protocol(hold_ms=400.0, window_ms=200.0)
    if group == "fit":
        return {f"fit_{i}": replace(base, depth_mm=i / 10) for i in (1, 3, 5)}
    if group == "check":
        return dict(
            low=replace(base, depth_mm=0.2),
            high=replace(base, depth_mm=0.4),
            fast=replace(base, depth_mm=0.4, ramp_ms=50.0),
            slow=replace(base, depth_mm=0.4, ramp_ms=200.0),
            small=replace(base, radius_mm=0.88, depth_mm=0.2),
            deep=replace(base, radius_mm=0.88, depth_mm=0.4),
        )
    if group == "step":
        return {
            "step_" + name: replace(p, dt_ms=1.0)
            for name, p in protocols("fit").items()
        }
    raise ValueError("Specify a predeclared reference group")


def diagnostic(row):
    f = row["mean"]["load_n"]
    if not f > 0:
        return dict(balanced=False)
    mismatch = abs(row["mean"]["support_n"] / f - 1)
    drift = abs(row["drift_n"]) / f
    geom = row["max_geometry_gap_n"] / f
    scatter = row["sd"]["load_n"] / f
    return dict(
        balanced=bool(
            mismatch <= 0.05
            and drift <= 0.02
            and geom <= 0.02
            and abs(row["unloaded_n"]) <= 1e-5
            and scatter <= 0.1
        ),
        support_gap_pct=100 * mismatch,
        drift_pct=100 * drift,
        geometry_pct=100 * geom,
        scatter_pct=100 * scatter,
    )


def read(directory, name, arm, p, digest):
    here = directory / f"{name}-{arm}"
    row = json.loads(here.with_suffix(".json").read_text())
    with np.load(here.with_suffix(".npz"), allow_pickle=False) as local:
        history = local["history"].copy()
        points = local["xyz_mm"].astype(float)
    if (
        row["mesh"] != digest
        or row["schema"] != PROTOCOL
        or row["structure"] != name
        or row["arm"] != arm
        or row["protocol"] != asdict(p)
        or row["device"] != "cpu"
        or row["material"] != asdict(Elastic())
        or row["diagnostic"] != diagnostic(row)
        or history.shape != (len(p.path), 8)
        or points.shape != (row["nodes"], 3)
        or not np.array_equal(history[:, 0], np.arange(len(p.path)) * p.dt_ms)
        or not np.array_equal(history[:, 1], p.path)
        or not np.isfinite(points).all()
        or not np.isfinite(history).all()
    ):
        raise ValueError("Mismatching reference, mesh, time grid or motion")
    for i, key in enumerate(
        (
            "load_n",
            "geometric_n",
            "support_n",
            "displacement_mm",
            "side_n",
            "overlap_mm",
        ),
        start=2,
    ):
        if not np.isclose(
            history[p.first :, i].mean(), row["mean"][key], rtol=1e-12, atol=1e-13
        ):
            raise ValueError("Inconsistent late mean")
    return row, history, points


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--mesh", type=Path, required=True)
    cli.add_argument("--case", choices=NAMES, required=True)
    cli.add_argument("--group", choices=("fit", "check", "step"), required=True)
    args = cli.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    name = args.case
    mesh, digest = load(args.mesh / f"{name}.npz")
    for arm, p in protocols(args.group).items():
        dest = args.directory / f"{name}-{arm}"
        row = solve(mesh, p, Elastic(), "cpu", record=dest.with_suffix(".npz"))
        row.update(
            schema=PROTOCOL,
            mesh=digest,
            arm=arm,
            structure=name,
            diagnostic=diagnostic(row),
        )
        dest.with_suffix(".json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        read(args.directory, name, arm, p, digest)
        print(
            name,
            arm,
            row["mean"]["load_n"],
            row["mean"]["displacement_mm"],
            row["diagnostic"],
            flush=True,
        )


if __name__ == "__main__":
    main()
