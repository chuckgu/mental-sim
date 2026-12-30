"""Independent wet /3 access checks in clear liquid, without flow or scores."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

from drillbench.studio.bath import Bath
from drillbench.studio.cannula import Path as Motion, SPEED, PORTAL
from drillbench.studio.current import Fluid, Boundary, Chamber
from drillbench.studio.lamina import Experiment, TOP
from drillbench.studio.lavage import (
    controller,
    check_clearance,
    Observation,
    Suction,
    DEFAULT_ACCESS,
)
from drillbench.studio.particles import Particles
from drillbench.studio.turbidity import Meter
from drillbench.studio.wet import irrigate, ACCESS_TASK


def clear(tape, source, n):
    """Re-cast the reference rays without particles after the actual park."""
    grid = tape.trial.world.grid
    box = Chamber(1 / n)
    water = Fluid(box, device="cpu")
    m = Meter(Particles(water, source))
    bone = tape.trial.world.case.lamina
    stock = tape.solid(len(tape.ends), fluid=True)[box.index_map(grid)]
    saved = tape.trial.samples
    x, y, z = saved["tip_mm"][-1] - TOP
    origin = saved["tip_mm"][tape.wash_tick - 1, 1] - TOP[1]

    def opened(tip):
        wc = Boundary(tip=tip, irrigation=0.0, mouth=PORTAL)
        water._boundary(stock, wc, water.star)
        count, geom, _ = m.floor(m.observe(), bone.thickness - bone.shell)
        if not count:
            raise RuntimeError("No reference rays")
        return count, geom

    rays, actual = opened((x, y, z))
    # Earlier design moved 3.06 mm toward the fixed oblique camera.
    _, previous = opened((-3.06, origin, z))
    return dict(pitch_mm=box.pitch, rays=rays, open=actual, negative_x=previous)


def check(tape):
    b = Bath(tape, resolution=DEFAULT_ACCESS, device="cpu")
    move = Motion(b)
    choose = controller("inside")
    cmd = Suction()
    rate = 0.0
    minimum = 0.0
    inspected = 0
    path = []
    for now in range(0, b.total, 1000):
        b.elapsed_us = now
        if now % 100000 == 0:
            tip, rpm = b.rotor()
            load = (
                float(tape.trial.samples["load_n"][b.tick() - 1]) if b.tick() else 0.0
            )
            obs = Observation(b.time_s, tip, rpm, load, 1.0, 0.0, cmd, move.mouth)
            cmd = choose(obs)
            move.command(cmd.mouth_mm, now)
        before = move.mouth
        move.step(now, now + 1000)
        if move.failed or move.tool.contacts:
            raise RuntimeError(f"Interference at {now} us")
        rate = max(rate, 1000.0 * math.dist(before, move.mouth))
        minimum = min(minimum, move.mouth[2])
        if (now + 1000) % 2000 == 0:
            tick = (now + 1000) // 2000
            # Repeat with the independent fixed-pose clearance guard for
            # every mechanical sample. It sees neither the next goal nor
            # a future opening in the stock.
            check_clearance(tape, tick, tick, move.mouth)
            inspected += 1
        if (now + 1000) % 100000 == 0 and now >= b.times[tape.wash_tick]:
            path.append(move.mouth)
    if rate > SPEED + 1.0e-6 or move.mouth != PORTAL:
        raise RuntimeError("Incomplete return or excessive speed")
    s = tape.trial.samples[tape.wash_tick :]
    return dict(
        endpoint_checks=inspected,
        minimum_z_mm=minimum,
        max_speed_mm_s=rate,
        contacts=move.tool.contacts,
        travel_mm=move.tool.distance_mm,
        actual_mm=path,
        pose_mm=(s["tip_mm"][-1] - TOP).tolist(),
        extra_cut_mm3=float(s["removed_mm3"].sum()),
        illumination=[clear(tape, b.source, n) for n in (3, 6, 9)],
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists")
    result = dict(task=ACCESS_TASK, interval_s=0.001, pose_sample_s=0.1)
    for name, w in (("narrow", 0.0), ("sweep", 3.0)):
        result[name] = check(irrigate(Experiment(width=w), capture=False))
        print(name, result[name]["illumination"], flush=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
