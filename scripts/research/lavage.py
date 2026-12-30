"""Compare causal suction policies on identical synthetic lamina histories."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter

from drillbench.studio.bath import Resolution
from drillbench.studio.lavage import CHOICES, evaluate, policy
from drillbench.studio.wet import record, ENGINE, TASK, Experiment
from drillbench.studio.wet_variation import VARIATIONS, vary

TESTS = {
    "base": Resolution(),
    "space": Resolution(1 / 6),
    "time": Resolution(1 / 3, 0.0005, 0.005),
    "both": Resolution(1 / 6, 0.0005, 0.005),
}


def comparison(tape, name, grid, variation, *, verify=False, device=None):
    source, energy = vary(tape.trial, VARIATIONS[variation])

    def run():
        return evaluate(
            tape,
            partial(policy, name),
            resolution=TESTS[grid],
            source=source,
            verify=verify,
            device=device,
        )

    r = run()
    a = r.summary
    row = dict(
        policy=name,
        resolution=grid,
        source=variation,
        recovery_s=a["recovery_s"],
        censored=a["censored"],
        mean_T=a["mean_transmission"],
        min_T=a["min_transmission"],
        last_T=a["end_transmission"],
        loss_s=a["exposure_loss_s"],
        liquid_ml=a["water_ml"]["aspirated"],
        floor_mm3=a["mineral_on_floor_mm3"],
        stock_mm3=a["mineral_on_stock_mm3"],
        mineral=a["mineral_mm3"],
        marrow=a["marrow_mm3"],
        pending_mm3=a["trapped_mm3"],
        offset_mm=a["release_offset_mm"],
        max_local_div_s=a["peak_divergence_s"],
        flow_error=a["max_flow_relative"],
        material_error=a["max_material_relative"],
        wall_s=a["wall_s"],
        active_s=a["active_s"],
    )
    if grid == "base" and name == "none":
        row["source_work"] = energy
        row["well_mixed"] = a["well_mixed"]
    if verify:
        b = run().summary
        row.update(
            digest=a["trace_digest"],
            second_digest=b["trace_digest"],
            repeat=b["trace_digest"] == a["trace_digest"],
            repeat_s=b["wall_s"],
        )
    return row


def report(suite, device=None):
    from drillbench.engine import wp

    wp.init()
    d = wp.get_device(device)
    grids = ("space", "time", "both") if suite == "resolution" else ("base",)
    conditions = tuple(VARIATIONS)[1:] if suite == "particles" else ("base",)
    choices = ("none", "beside") if suite == "particles" else CHOICES
    result = dict(
        engine=ENGINE,
        task=TASK,
        device=d.name,
        warp=wp.__version__,
        resolution={k: asdict(TESTS[k]) for k in grids},
        variations={k: asdict(VARIATIONS[k]) for k in conditions},
        paths={},
    )
    for path, width in (("sweep", 3.0), ("narrow", 0.0)):
        start = perf_counter()
        tape = record(Experiment(width=width), capture=False)
        rt = perf_counter() - start
        m = tape.trial.summary
        info = result["paths"][path] = dict(
            mechanical_wall_s=rt,
            through_s=m["through_s"],
            duration_s=m["elapsed_s"] + 4,
            removed_mm3=m["removed_mm3"],
            steps=m["steps"],
            runs=[],
        )
        for grid in grids:
            for variant in conditions:
                for name in choices:
                    print(
                        path, grid, variant, name, file=sys.stderr, end=" ", flush=True
                    )
                    row = comparison(
                        tape, name, grid, variant, verify=suite == "controls", device=d
                    )
                    info["runs"].append(row)
                    print(
                        round(row["wall_s"], 2),
                        row["recovery_s"],
                        round(row["floor_mm3"], 3),
                        row.get("repeat", ""),
                        file=sys.stderr,
                        flush=True,
                    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite", choices=("controls", "resolution", "particles"), default="controls"
    )
    p.add_argument("--device")
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    if opts.out.exists():
        p.error("Output already exists")
    data = report(opts.suite, opts.device)
    with opts.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    if any(
        r.get("repeat", True) is False
        for p in data["paths"].values()
        for r in p["runs"]
    ):
        raise SystemExit("Repetition mismatch")


if __name__ == "__main__":
    main()
