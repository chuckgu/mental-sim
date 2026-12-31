"""Reproduce a frictionless ball indenting a free, pressurized dural tube."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from drillbench.studio.dura_contact import (
    Indent,
    Tube,
    measure,
    RADIUS,
    STIFFNESS,
    SUBDIVISIONS,
    STRAIN,
    STRESS_MPA,
)
from drillbench.studio.flavum import NOISE_N

# Both meshes at the base pressure, one additional low-head experiment.
PLAN = ((1, 15.3), (2, 15.3), (2, 3.0))
READ_MM = (0.2, 0.5, 1.0, 2.0, 3.0)


def threshold(rows, periods, multiple, bias_mn=0):
    """First upward crossing. The force is a fixed-pose mean, not a dynamic stop."""
    force = multiple * NOISE_N / math.sqrt(periods) + bias_mn / 1000
    for a, b in zip(rows, rows[1:]):
        lo, hi = a["reaction_n"][2], b["reaction_n"][2]
        if lo < force <= hi:
            d0, d1 = a["depth_mm"], b["depth_mm"]
            return dict(
                force_n=force,
                depth_mm=d0 + (d1 - d0) * (force - lo) / (hi - lo),
                bracket_mm=[d0, d1],
            )
    return dict(force_n=force, depth_mm=None, bracket_mm=None)


def trial(body, head_cm, path):
    rows = [measure(body, x, d) for d, x in path]
    if [r["depth_mm"] for r in rows] != [i / 10 for i in range(31)]:
        raise ValueError("Incomplete displacement curve")
    z = np.array([r["reaction_n"][2] for r in rows])
    u = np.array([r["potential_nmm"] for r in rows])
    work = float(np.sum((z[1:] + z[:-1]) * 0.05))
    return dict(
        head_cm=head_cm,
        refinement=body.tube.n,
        layer_mm=body.tube.thickness_mm / body.tube.n,
        pitch_mm=0.25 / body.tube.n,
        unloaded_crown_mm=float(body.crown[2]),
        zero_shift_mm=body.zero_shift_mm,
        pressure_mpa=body.pressure,
        work_nmm=work,
        potential_change_nmm=float(u[-1] - u[0]),
        thresholds={
            f"ms_{2 * n}_sd_{m}_bias_{b}": threshold(rows, n, m, b)
            for n, m, b in ((1, 1, 0), (1, 3, 0), (50, 1, 0), (50, 3, 0), (50, 3, 20))
        },
        trace=rows,
    )


def assemble(trials):
    if tuple((t["refinement"], t["head_cm"]) for t in trials) != PLAN:
        raise ValueError("Unexpected mesh or pressure")
    return dict(
        format="dura-contact/1",
        axis_order=["axial", "hoop"],
        sphere_radius_mm=RADIUS,
        tube_radius_mm=Tube.radius_mm,
        tube_length_mm=Tube.length_mm,
        wall_mm=Tube.thickness_mm,
        stiffness_n_mm3=STIFFNESS,
        subdivisions=SUBDIVISIONS,
        strength_mpa=STRESS_MPA.tolist(),
        strain_limit=STRAIN.tolist(),
        noise_n=NOISE_N,
        period_ms=2,
        read_mm=READ_MM,
        trials=trials,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trials = []
    for n, head in PLAN:
        body = Indent(n, head)
        trials.append(trial(body, head, body.path()))
    args.output.write_text(
        json.dumps(assemble(trials), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
