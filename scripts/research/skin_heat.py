"""Convergence checks with no optical inputs or tissue outcome calibration."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from drillbench.skin.heat import Boundary, Heat, INSULATED, Mesh
from drillbench.skin.materials import THERMAL


def surface(pitch, device):
    # Fixed surface temperature, initial temperature 33 C. Deep wall is
    # over twenty diffusion lengths away. Compare cell centres not boundary.
    material = THERMAL["dermis"]
    s = Heat(Mesh.uniform(material, (round(2 / pitch), 1, 1), pitch), device=device)
    total = 0.05
    s.advance(total, bath=Boundary(math.inf, 10.0))
    length = 2 * math.sqrt(material.alpha_mm2_s * total)
    z = (np.arange(s.size) + 0.5) * pitch
    exact = np.array([math.erfc(q / length) for q in z])
    calc = (s.initial_c - s.temperatures().ravel()) / 23.0
    return dict(
        pitch_mm=pitch,
        seconds=total,
        steps=s.steps,
        max_error=float(abs(calc - exact).max()),
        balance=s.balance(),
    )


def cylinder(pitch, device):
    # Infinite axially, no z flux. A disk is integrated exactly at the
    # lateral wall of the hot inclusion to remove radius staircasing.
    from drillbench.studio.bioheat import disk

    material = THERMAL["blood"]
    radius = 0.10
    n = 2 * round(0.8 / pitch) + 1
    u = (np.arange(n) - n // 2) * pitch
    initial = 33.0 + 40 * disk(u, u, pitch, radius)[None]
    s = Heat(Mesh.uniform(material, (1, n, n), pitch), device=device)
    s.start(initial)
    half = radius**2 / (4 * material.alpha_mm2_s * math.log(2))
    times = np.array([0.25, 0.5, 1.0, 1.5, 2.0]) * half
    errors = []
    values = []
    for t in times:
        s.advance(float(t - s.elapsed_s), bath=INSULATED)
        centre = float((s.temperatures()[0, n // 2, n // 2] - 33) / 40.0)
        errors.append(
            abs(
                centre - (1.0 - math.exp(-(radius**2) / (4 * material.alpha_mm2_s * t)))
            )
        )
        values.append(centre)
    return dict(
        pitch_mm=pitch,
        half_s=half,
        steps=s.steps,
        centre_ratios=values,
        max_error=max(errors),
        balance=s.balance(),
    )


def run(device):
    return {
        f.__name__: [f(h, device) for h in (0.02, 0.01, 0.005)]
        for f in (surface, cylinder)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    text = json.dumps(run(a.device), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(text + "\n")
    else:
        print(text)
