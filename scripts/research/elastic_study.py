"""Controlled VBD indentation comparisons. Each invocation runs one fresh model."""

from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path

import numpy as np

from .indentation import Elastic
from .newton_vbd import Protocol, compare, flat


def conditions():
    def case(*, pitch_mm=0.5, width_mm=10.0, device="cpu", **kwargs):
        return replace(Protocol(), **kwargs), dict(
            pitch_mm=pitch_mm, width_mm=width_mm, device=device
        )

    return dict(
        standard=case(),
        repeat=case(),
        coarse=case(pitch_mm=1.0),
        third=case(pitch_mm=1 / 3),
        wide=case(width_mm=16.0),
        wider=case(width_mm=24.0),
        wide_third=case(width_mm=16.0, pitch_mm=1 / 3),
        half_dt=case(dt_ms=1.0),
        short=case(iterations=12),
        long=case(iterations=48),
        flexible=case(stiffness_n_m=500.0),
        stiff=case(stiffness_n_m=2000.0),
        undamped=case(damping=0.0),
        gpu=case(device="cuda:0"),
        gpu_repeat=case(device="cuda:0"),
    )


def assess(case, row):
    p, options = conditions()[case]
    if row["protocol"] != asdict(p) or any(row[k] != v for k, v in options.items()):
        raise ValueError("Run does not match the reference condition")
    load = row["mean"]["load_n"]
    if not load > 0 or not row["min_j_at_endpoints"] > 0:
        raise ValueError("Invalid deformation or load")
    mismatch = abs(row["mean"]["support_n"] / load - 1)
    drift = abs(row["drift_n"]) / load
    geometry = row["max_geometry_gap_n"] / load
    return dict(
        difference_pct=100 * (load / row["bonded_n"] - 1),
        support_gap_pct=100 * mismatch,
        drift_pct=100 * drift,
        balanced=bool(
            mismatch <= 0.05
            and drift <= 0.02
            and geometry <= 0.02
            and abs(row["unloaded_n"]) <= 1e-5
            and row["sd"]["load_n"] / load <= 0.10
        ),
    )


def summarize(directory):
    runs = {}
    for name in conditions():
        row = json.loads((directory / f"{name}.json").read_text())
        if row["material"] != asdict(Elastic()):
            raise ValueError("Reference material mismatch")
        runs[name] = dict(**row, metrics=assess(name, row))
    contacts = [
        json.loads((directory / f"contact-{k}.json").read_text()) for k in (1, 2)
    ]
    if any(x["steps"] != len(Protocol().path) for x in contacts):
        raise ValueError("Incomplete contact order check")
    with (
        np.load(directory / "gpu.npz", allow_pickle=False) as a,
        np.load(directory / "gpu_repeat.npz", allow_pickle=False) as b,
    ):
        traces = [a["history"], b["history"]]
        if any(
            x.shape != (len(Protocol().path), 8)
            or not np.array_equal(x[:, 1], Protocol().path)
            for x in traces
        ):
            raise ValueError("Missing steps in a GPU run")
        delta = np.abs(traces[0] - traces[1])
        end_diff = float(np.max(np.abs(a["xyz_mm"] - b["xyz_mm"])))
    return dict(
        schema="drillbench.indentation/1",
        contact_checks=contacts,
        max_cuda_diff=dict(
            axial_n=float(delta[:, 2].max()),
            side_n=float(delta[:, 6].max()),
            side_steps=int(np.count_nonzero(delta[:, 6])),
            final_position_mm=end_diff,
        ),
        newton="1.9.0",
        warp="1.19.0",
        runs=runs,
        repeat=dict(
            cpu=compare(runs["standard"], runs["repeat"]),
            cuda=compare(runs["gpu"], runs["gpu_repeat"]),
            audit={
                k: contacts[0][k] == contacts[1][k]
                for k in ("raw", "indices", "q", "velocity", "by_node", "sum")
            },
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", choices=conditions())
    group.add_argument("--out", type=Path)
    args = cli.parse_args()
    path = args.directory
    if args.out:
        data = summarize(path)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(data["repeat"])
        return
    case = args.case
    path.mkdir(exist_ok=True, parents=True)
    p, options = conditions()[case]
    row = flat(p, Elastic(), **options, record=path / f"{case}.npz")
    print(case, row["digest"][:16], row["mean"], assess(case, row), flush=True)
    (path / f"{case}.json").write_text(
        json.dumps(row, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
