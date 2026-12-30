"""Packet resolution cost on both fixed /3 access trajectories.

No ranks. The cloud is transported once for each quadrature setting, then
reobserved at the last instant without advancing the fluid or the policy.
"""

import argparse
import json
from pathlib import Path
from dataclasses import replace, asdict
from statistics import mean, stdev
import time

import numpy as np

from drillbench.studio.lavage import Lavage, DEFAULT_ACCESS, controller
from drillbench.studio.cloud import MINERAL, ASPIRATED
from drillbench.studio.turbidity import ROI, clarity
from drillbench.studio.visibility import half_mask
from drillbench.studio.wet import irrigate, Experiment


COARSE = 0.0172
FINE = 0.0086


def inspect(sim):
    b = sim.bath
    t = b.tape
    s = b.source
    meter = sim.meter
    p = b.cloud
    bone = t.trial.world.case.lamina
    floor = bone.thickness - bone.shell
    group = s.phase == MINERAL
    active = p.status.numpy() < ASPIRATED
    area = meter.area.numpy().copy()
    prefix = s.end(b.seconds[t.wash_tick])

    def read():
        tau = meter.observe()
        v = meter.floor_detail(tau, floor)
        eligible = ROI & (meter.reference >= floor - 1.0e-5)
        sight = eligible & (np.abs(meter.ledge.numpy() - meter.reference) <= 1.0e-5)
        if not np.any(sight):
            raise RuntimeError("No observation of the final bed")
        return dict(
            transmission=clarity(tau),
            **asdict(v),
            half_visible=meter.floor_detail(tau, floor, half=True).visible,
            mean_tau=float((tau.sum(axis=2) + meter.cover_tau[:, :, 0])[sight].mean()),
        )

    full = read()
    bins = {}
    repeats = []
    try:
        for name, use in (
            ("under_16_um", group & (s.diameter_mm < 0.016)),
            ("16_to_75_um", group & (s.diameter_mm >= 0.016) & (s.diameter_mm < 0.075)),
            ("at_least_75_um", group & (s.diameter_mm >= 0.075)),
            ("marrow", ~group),
        ):
            meter.area.assign(area * use)
            bins[name] = dict(
                count=int(np.sum(active & use)),
                volume_mm3=float(s.volume_mm3[active & use].sum()),
                **read(),
            )
        if abs(sum(r["mean_tau"] for r in bins.values()) - full["mean_tau"]) > 1.0e-5:
            raise RuntimeError("Channel sum differs from total path depth")
        meter.area.assign(area)
        for k in range(32):
            meter.mask.assign(half_mask(len(area), prefix, k))
            repeats.append(read()["half_visible"])
    finally:
        meter.area.assign(area)
        meter.mask.assign(meter.selected)
        meter.observe()
    return dict(
        full=full,
        isolated=bins,
        half_samples=repeats,
        half_mean=mean(repeats),
        half_sd=stdev(repeats),
        area_error=max(meter.area_error(), meter.area_error(half=True)),
    )


def solve(tape, bound, phase=0):
    case = replace(DEFAULT_ACCESS, max_extinction_mm2=bound, offset_s=phase / 1000)
    t = time.perf_counter()
    sim = Lavage(tape, resolution=case)
    policy = controller("inside")
    while not sim.done:
        obs = sim.step(policy(sim.observe()))
        if sim.bath.tick() >= tape.wash_tick:
            bone = tape.trial.world.case.lamina
            sim.meter.floor_detail(sim.tau, bone.thickness - bone.shell)
    elapsed = time.perf_counter() - t
    if sim.motion.failed or sim.motion.tool.contacts:
        raise RuntimeError("Incompatible mechanical trace")
    record = sim.bath.report()
    return dict(
        max_extinction_mm2=bound,
        path="narrow" if tape.trial.world.case.width == 0 else "sweep",
        phase_ms=phase,
        half_seed=sim.half_seed,
        floor_mm3=record["mineral_on_floor_mm3"],
        engine=case.engine,
        task=tape.task,
        packets=sim.bath.cloud.end,
        elapsed_s=elapsed,
        observation_s=obs.time_s,
        mineral_mm3=record["mineral_mm3"],
        marrow_mm3=record["marrow_mm3"],
        water_ml=record["water_ml"],
        home_mm=sim.motion.mouth,
        **inspect(sim),
    )


def selection(rows):
    """Two orders per path. Pick one ceiling for every trial, using cost only."""
    index = {
        (r["path"], r["phase_ms"], r["max_extinction_mm2"]): r["elapsed_s"]
        for r in rows
    }
    expected = {
        (path, k, b)
        for path in ("sweep", "narrow")
        for k in (0, 3)
        for b in (COARSE, FINE)
    }
    if (
        len(rows) != len(expected)
        or index.keys() != expected
        or any(not (0 < x < np.inf) for x in index.values())
    ):
        raise ValueError("Incomplete timing pairs")
    ratios = {}
    for path in ("narrow", "sweep"):
        a, b = (sum(index[path, k, bound] for k in (0, 3)) for bound in (COARSE, FINE))
        ratios[path] = b / a
    return dict(
        fine_over_coarse=ratios,
        selected_mm2=FINE if max(ratios.values()) <= 1.30 else COARSE,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists")
    results = []
    for width in (0.0, 3.0):
        tape = irrigate(Experiment(width=width), capture=False)
        # Same /6 solver and control sequence. Warm-up excluded from wall time.
        warm = Lavage(
            tape, resolution=replace(DEFAULT_ACCESS, max_extinction_mm2=COARSE)
        )
        warm.step(controller("inside")(warm.observe()))
        del warm
        for phase in (0, 3):
            for cap in (COARSE, FINE) if not phase else (FINE, COARSE):
                r = solve(tape, cap, phase)
                print(
                    width,
                    phase,
                    cap,
                    r["packets"],
                    r["elapsed_s"],
                    r["full"],
                    r["half_sd"],
                    flush=True,
                )
                results.append(r)
    trial = dict(**selection(results), runs=results)
    with args.out.open("x") as f:
        json.dump(trial, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
