"""Check the lift on both physical tapes and ray-test the unobstructed liquid."""

import argparse
import json
from pathlib import Path

import numpy as np

from drillbench.studio.cloud import release
from drillbench.studio.current import Chamber, Boundary, Fluid
from drillbench.studio.lamina import Experiment, RADIUS, TOP
from drillbench.studio.particles import Particles
from drillbench.studio.turbidity import Meter
from drillbench.studio.wet import wash, WASH_TASK, LIFT_MM_S, LIFT_S, WASH_S


def clear_water(tape, n):
    """No pressure solve or scatterers. Isolate the opaque field of view."""
    t = tape.trial
    g = t.world.grid
    box = Chamber(1 / n)
    index = box.index_map(g)
    water = Fluid(box, device="cpu")
    meter = Meter(Particles(water, release(t)))
    bone = t.world.case.lamina
    s = t.samples
    rays = None
    values = []
    ticks = [f.tick for f in t.frames if f.tick >= tape.wash_tick]
    for k in ticks:
        pos = s["tip_mm"][k - 1] - TOP
        bc = Boundary(tip=tuple(pos), irrigation=0.0)
        water._boundary(tape.solid(k, fluid=True)[index], bc, water.star)
        tau = meter.observe()
        count, geom, visible = meter.floor(tau, bone.thickness - bone.shell)
        if not count or geom != visible or (rays is not None and count != rays):
            raise RuntimeError("Inconsistent clear-water reference")
        rays = count
        values.append(geom)
    return dict(pitch_mm=box.pitch, rays=rays, open=values)


def mechanical(tape):
    t = tape.trial
    k = tape.wash_tick
    s = t.samples[k:]
    z = s["tip_mm"][:, 2] - TOP[2] - RADIUS
    start = t.samples["time_s"][k - 1]
    out = np.flatnonzero(z >= 0.0)
    clear = float(s["time_s"][out[0]] - start) if len(out) else None
    if len(out) and (z[out[0] :] < 0.0).any():
        raise RuntimeError("Burr re-entered the fixture")
    return dict(
        withdraw=tape.withdraw,
        stop_pose_mm=(t.samples["tip_mm"][k - 1] - TOP).tolist(),
        final_pose_mm=(s["tip_mm"][-1] - TOP).tolist(),
        start_s=float(start),
        clear_from_start_s=clear,
        wall_s=t.summary["wall_s"],
        extra_cut_mm3=float(s["removed_mm3"].sum()),
        expelled_marrow_mm3=float(
            t.pore["volume_mm3"][t.samples["pore_end"][k - 1] :].sum()
        ),
        peak_load_n=float(s["load_n"].max()),
        peak_overlap_mm=float(s["overlap_mm"].max()),
        peak_balance_n=float(s["force_residual_n"].max()),
        alarm_s=float(s["dt_s"][s["alarm"]].sum()),
        clear_water=[clear_water(tape, n) for n in (3, 6, 9)],
    )


def report():
    paths = {}
    for path, width in (("sweep", 3.0), ("narrow", 0.0)):
        a, b = (wash(Experiment(width=width), withdraw=x) for x in (False, True))
        k = a.wash_tick
        if k != b.wash_tick:
            raise RuntimeError("Mismatched lift times")
        np.testing.assert_array_equal(a.trial.samples[:k], b.trial.samples[:k])
        for name in ("marrow", "parcels"):
            np.testing.assert_array_equal(
                getattr(a.trial, name), getattr(b.trial, name)
            )
        paths[path] = dict(
            identical_cut_steps=k, hold=mechanical(a), lift=mechanical(b)
        )
    return dict(
        task=WASH_TASK,
        duration_s=WASH_S,
        lift_s=LIFT_S,
        command_mm_s=LIFT_MM_S,
        sample_s=0.1,
        paths=paths,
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
