"""Estimate a range for drill cooling from near-wall liquid speeds in lavage /6.

This diagnostic does not alter the wash, compute drilling temperatures or fit
any measured temperature. A stationary post-cut hold keeps a wall in range.
"""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from drillbench.studio.lamina import RADIUS, Experiment
from drillbench.studio.wet import irrigate
from drillbench.studio.saline import RHO, MU, IRRIGATION
from drillbench.studio.thermometry import PROPERTIES, Tissue

LENGTH_M = 0.003
REACH_MM = 1.0


def adjacent(kind):
    from drillbench.studio.current import STOCK, FREE

    rock = kind == STOCK
    touch = np.zeros_like(rock)
    for axis in range(3):
        m, n = touch.swapaxes(0, axis), rock.swapaxes(0, axis)
        m[:-1] |= n[1:]
        m[1:] |= n[:-1]
    return touch & (kind == FREE)


def near(bath):
    f = bath.fluid
    bc = bath.last
    dist = sum((coord - x) ** 2 for coord, x in zip(f.box.xyz, bc.tip, strict=True))
    mask = (
        adjacent(f.kind.numpy())
        & (dist <= (RADIUS + REACH_MM) ** 2)
        & (dist >= RADIUS**2)
    )
    speeds = np.linalg.norm(f.velocity.numpy()[mask].astype(np.float64), axis=1)
    if not np.isfinite(speeds).all():
        raise ArithmeticError("Non-finite carrier speed")
    return speeds


def film(mm_s):
    water = PROPERTIES[Tissue.WATER]
    pr = MU * water.heat_capacity / water.conductivity
    re = RHO * LENGTH_M * (np.asarray(mm_s) * 1.0e-3) / MU
    return 0.664 * np.sqrt(re) * pr ** (1 / 3) * water.conductivity / LENGTH_M


def distribution(frames):
    if not any(len(x) for x in frames):
        raise ValueError("No local wall exposure")
    data = np.concatenate(frames)
    result = dict(
        cells=len(data), frames=len(frames), empty=sum(not x.size for x in frames)
    )
    for pc in (5, 50, 95):
        v = float(np.percentile(data, pc))
        result[f"p{pc}_mm_s"] = v
        result[f"h{pc}_w_m2k"] = float(film(v))
    return result


def collect(device):
    from drillbench.studio.lavage import Lavage, Suction

    case = Experiment()
    if case.version != 1:
        raise ValueError("Use the original wash")
    tape = irrigate(case, withdraw=False, capture=False)
    sim = Lavage(tape, device=device)
    b = sim.bath
    by_phase = {"spin": [], "hold": []}
    observations = []
    t0 = perf_counter()
    while not sim.done:
        sim.step(Suction())
        if sim.motion.failed:
            raise ArithmeticError("Unexpected tube collision")
        phase = "spin" if b.last.rpm > 0 else "hold"
        rows = near(b)
        by_phase[phase].append(rows)
        readings = distribution([rows]) if len(rows) else {}
        observations.append(
            dict(
                time_s=b.time_s,
                rotation_rpm=float(b.last.rpm),
                phase=phase,
                count=len(rows),
                **readings,
            )
        )
        print(
            round(b.time_s, 3),
            phase,
            len(rows),
            round(readings.get("p50_mm_s", 0), 3),
            round(readings.get("p95_mm_s", 0), 3),
            round(perf_counter() - t0, 1),
            flush=True,
        )
    return dict(
        engine=b.resolution.engine,
        task=tape.task,
        mechanics=case.version,
        device=str(b.fluid.device),
        pitch_mm=b.resolution.pitch,
        length_mm=1000 * LENGTH_M,
        reach_mm=REACH_MM,
        irrigation_ml_min=IRRIGATION,
        withdraw=False,
        suction_ml_min=0.0,
        peak_relative=b.max_relative,
        pooled={k: distribution(v) for k, v in by_phase.items()},
        observations=observations,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = collect(args.device)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["pooled"])


if __name__ == "__main__":
    main()
