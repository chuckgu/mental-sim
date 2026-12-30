"""Compare the velocity laws with matched source, sink and packet clocks."""

import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.engine import wp
from drillbench.studio.bath import Resolution
from drillbench.studio.lavage import evaluate, Suction, policy
from drillbench.studio.wet import record, TASK, Experiment


def command(name, obs):
    if name == "fixed":
        return Suction((3.0, 0.0, 0.8), True, 120.0)
    return policy(name, obs)


def compare(tape, n, name):
    result = []
    stamp = None
    cases = ["projection", "inertial"]
    if tape.trial.world.case.width and name in ("none", "fixed"):
        cases.insert(1, "stokes")
    for law in cases:
        settings = Resolution(
            pitch=1 / n, inertia=law != "projection", convection=law == "inertial"
        )
        run = evaluate(tape, partial(command, name), resolution=settings)
        r = run.summary
        source = run.source
        digest = sha256()
        for array in (
            source.time_s,
            source.position_mm,
            source.diameter_mm,
            source.volume_mm3,
            source.velocity_mm_s,
            source.phase,
            source.density,
        ):
            digest.update(np.ascontiguousarray(array))
        digest.update(
            json.dumps(
                [(x["time_s"], x["tick"], x["action"]) for x in run.trace],
                sort_keys=True,
            ).encode()
        )
        key = digest.hexdigest()
        if stamp is not None and stamp != key:
            raise RuntimeError("Differences in source or command history")
        stamp = key
        mineral = r["mineral_mm3"]
        row = dict(
            law=law,
            engine=r["engine"],
            settings=asdict(settings),
            volume_relative=r["max_material_relative"],
            water_relative=r["max_flow_relative"],
            divergence_s=r["peak_divergence_s"],
            solves=r["solves"],
            restarts=r["cold_retries"],
            packing=r["packing"],
            mineral_mm3=mineral,
            marrow_mm3=r["marrow_mm3"],
            floor_mm3=r["mineral_on_floor_mm3"],
            tool_mm3=r["mineral_on_tool_mm3"],
            aspirated_fraction=mineral["aspirated"] / mineral["released"],
            liquid_ml=r["water_ml"]["aspirated"],
            mean_T=r["mean_transmission"],
            min_T=r["min_transmission"],
            last_T=r["end_transmission"],
            cutting_median_T=float(
                np.median(
                    [v["transmission"] for v in run.trace if v["time_s"] < r["off_s"]]
                )
            ),
            recovery_s=r["recovery_s"],
            censored=r["censored"],
            wall_s=r["wall_s"],
            duration_s=r["time_s"],
        )
        print(
            name,
            n,
            law,
            round(row["wall_s"], 2),
            round(row["mean_T"], 4),
            r["recovery_s"],
            round(row["aspirated_fraction"], 4),
            flush=True,
        )
        result.append(row)
    return dict(policy=name, pitch_mm=1 / n, source_actions=stamp, laws=result)


def report():
    wp.init()
    pairs = {}
    for path, width in (("sweep", 3.0), ("narrow", 0.0)):
        start = perf_counter()
        tape = record(Experiment(width=width), capture=False)
        mechanical = perf_counter() - start
        pairs[path] = dict(
            mechanical_s=mechanical,
            cut_s=tape.trial.summary["elapsed_s"],
            through_s=tape.trial.summary["through_s"],
            comparisons=[],
        )
        names = ("none", "fixed", "beside", "portal") if width else ("none", "beside")
        for n in (3, 6):
            for name in names:
                pairs[path]["comparisons"].append(compare(tape, n, name))
    return dict(
        task=TASK, device=wp.get_device().name, warp=wp.__version__, paths=pairs
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        p.error("Output already exists")
    result = report()
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
