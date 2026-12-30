"""Same /2 tape and outlet points across carrier grids. Independent cell audits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from drillbench.studio.lavage import Lavage, Resolution, policy
from drillbench.studio.wet import record, PROJECTED, TASK, Experiment
from .occupancy import inspect


def run(tape, n, fill, choice):
    start = perf_counter()
    sim = Lavage(
        tape,
        resolution=Resolution(
            pitch=1 / n, fill=fill, inertia=False, coupling_s=0.01, offset_s=None
        ),
    )
    b = sim.bath
    samples = []
    extra = 0.0
    while not sim.done:
        sim.step(policy(choice, sim.observe()))
        if b.elapsed_us % 500000 == 0 or sim.done:
            begin = perf_counter()
            frame = inspect(sim)
            if (
                frame["peak"] > fill + 1e-8
                or frame["issued_in_solid_mm3"] > 0
                or frame["isolated_packets_mm3"] > 0
            ):
                raise RuntimeError(f"Local capacity audit failed {frame}")
            samples.append(frame)
            extra += perf_counter() - begin
    r = b.report()
    return dict(
        path="sweep" if tape.trial.world.case.width else "narrow",
        policy=choice,
        pitch_mm=1 / n,
        fill=fill,
        wall_s=perf_counter() - start - extra,
        duration_s=b.time_s,
        outlets=sha256(np.ascontiguousarray(b.source.position_mm)).hexdigest(),
        raw=r["raw_packets"],
        packets=r["packets"],
        outlet_travel_mm=r["release_offset_mm"],
        raster_correction_mm=r["raster_adjustment_mm"],
        material_error=r["max_material_relative"],
        flow_error=r["max_flow_relative"],
        div_s=r["peak_divergence_s"],
        packing=r["packing"],
        mineral_mm3=r["mineral_mm3"],
        marrow_mm3=r["marrow_mm3"],
        floor_mm3=r["mineral_on_floor_mm3"],
        tool_mm3=r["mineral_on_tool_mm3"],
        audits=len(samples),
        independent_max={
            k: max(a[k] for a in samples) for k in samples[0] if k != "time_s"
        },
    )


def report():
    from drillbench.engine import wp

    wp.init()
    records = []
    for width, name in [(3.0, "none"), (0.0, "beside")]:
        tape = record(Experiment(width=width), capture=False)
        ref = None
        for n, fill in (
            [(3, 0.6), (6, 0.6), (9, 0.6), (6, 0.50), (6, 0.64)]
            if width
            else [(3, 0.6), (6, 0.6)]
        ):
            print("Calculating", width, n, fill, flush=True)
            row = run(tape, n, fill, name)
            if ref is not None and ref != row["outlets"]:
                raise RuntimeError("Grid-dependent source")
            ref = row["outlets"]
            print(
                "OK",
                row["floor_mm3"],
                row["tool_mm3"],
                row["wall_s"],
                row["independent_max"],
                flush=True,
            )
            records.append(row)
    return dict(
        engine=PROJECTED,
        task=TASK,
        device=wp.get_device().name,
        warp=wp.__version__,
        runs=records,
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
