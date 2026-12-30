"""Reproduce the saline controls and full default 20 s material budgets."""

import argparse
import json
from pathlib import Path

from drillbench.studio.bath import Bath
from drillbench.studio.wet import record
from drillbench.studio.saline import terminal_mm_s, reach_mm, IRRIGATION, mix


def controls():
    velocities = {str(d): terminal_mm_s(d / 1000) for d in [15, 55, 125, 420]}
    radii = {
        str(d): dict(
            free=reach_mm(120, d / 1000), wall=reach_mm(120, d / 1000, wall=True)
        )
        for d in [125, 420]
    }
    tau = 3700 / (IRRIGATION * 1000 / 60)
    return dict(
        terminal_mm_s=velocities,
        radius_mm=radii,
        tank=dict(
            volume_mm3=3700,
            irrigation_ml_min=IRRIGATION,
            tau_s=tau,
            after_tau=mix(1.0, 0.0, 3700, IRRIGATION, tau),
            steady_fraction=mix(0.0, 3.6, 3700, IRRIGATION, 50 * tau),
        ),
    )


def report(device=None):
    tape = record(capture=False)
    result = dict(controls=controls(), through_s=tape.trial.summary["through_s"])
    for key, mouth, q in [
        ("irrigation_only", None, 0.0),
        ("fixed_sink", (3.0, 0.0, 0.8), 120.0),
    ]:
        bath = Bath(tape, device=device)
        bath.advance(20.0, mouth=mouth, suction=q)
        result[key] = bath.report()
        result[key].update(mouth_mm=mouth, requested_ml_min=q)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device")
    opts = p.parse_args()
    data = report(opts.device)
    with opts.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
