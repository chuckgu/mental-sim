"""Hindered settling in the uniform interior of a closed batch column."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from drillbench.studio.current import Chamber, Fluid, Boundary
from drillbench.studio.cloud import Source, MINERAL, SUSPENDED
from drillbench.studio.particles import Particles
from drillbench.studio.capacity import Packing
from drillbench.studio.saline import RHO, MU, NU, GRAVITY, terminal_mm_s
from drillbench.studio.cut import GRAIN_KG_M3


def multiplier_only(d, exponent, phi):
    """Scalar force balance with unmodified Reynolds number for the raw rule."""
    rho = GRAIN_KG_M3
    w = GRAVITY * (rho - RHO) / rho
    beta = 18.0e6 * MU / (rho * d * d)

    def equation(v):
        re = v * d / NU
        correction = 1 + 0.15 * re**0.687 if re < 1000 else 0.44 * re / 24
        return beta * v * correction * (1 - phi) ** (-exponent) - w

    return brentq(equation, 0, w / beta)


def column(phi, d, exponent=4.48, *, device=None):
    water = Fluid(Chamber(), device=device)
    b = water.box
    world = np.stack(np.broadcast_arrays(*b.xyz), axis=-1)
    side = np.maximum(abs(world[..., 0]), abs(world[..., 1]))
    wall = (side >= 1.5) & (side < 2.0)
    water.update(wall, Boundary(tip=(0.0, 0.0, 17.0), irrigation=0.0), reset=True)
    # A sealed 3 x 3 x 16 mm column. Resolve the lower packing front
    # with vertical subcell quadrature, not an indivisible 40%-cell weight.
    centres = world[(side < 1.5) & (abs(world[..., 2]) < 8.0)]
    per_cell = 8
    x = np.repeat(centres, per_cell, axis=0)
    x[:, 2] += b.pitch * np.tile(
        (np.arange(per_cell) + 0.5) / per_cell - 0.5, len(centres)
    )
    n = len(x)
    source = Source(
        np.zeros(n),
        x,
        np.zeros_like(x),
        np.full(n, d),
        np.full(n, GRAIN_KG_M3),
        np.full(n, phi * b.pitch**3 / per_cell),
        np.full(n, MINERAL),
    )
    p = Particles(water, source)
    p.end = n
    p.status.zero_()
    packing = Packing(p, exponent=exponent)
    packing.enforce(water.kind)
    for i in range(80):
        p.advance(i * 0.001, (i + 1) * 0.001, 0.001)
        packing.enforce(water.kind)
    r = packing.report()
    if (
        np.any(p.status.numpy() >= 2)
        or r["max_fill"] > r["limit"]
        or np.max(np.abs(p.position.numpy()[:, :2])) >= 1.5
    ):
        raise RuntimeError("Closed column leaked or exceeded its capacity")
    interior = np.abs(p.position.numpy()[:, 2]) < 1
    v = -p.velocity.numpy()[interior, 2]
    if not len(v) or np.any(p.status.numpy()[interior] != SUSPENDED):
        raise RuntimeError("The settling front reached the observation band")
    speed = terminal_mm_s(d)
    target = speed * (1 - phi) ** exponent
    naive = multiplier_only(d, exponent, phi)
    return dict(
        phi=phi,
        diameter_um=d * 1000,
        n=exponent,
        free_mm_s=speed,
        target_mm_s=target,
        multiplier_only_mm_s=naive,
        multiplier_relative=naive / target - 1.0,
        measured_mm_s=float(np.mean(v, dtype=float)),
        worst_relative=float(np.max(np.abs(v / target - 1.0))),
        count=int(len(v)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    if path.exists():
        parser.error("Output already exists")
    rows = [
        column(phi, d, n)
        for n in [4.48, 4.65]
        for phi in [0.05, 0.2, 0.4]
        for d in [0.015, 0.055, 0.125, 0.420]
    ]
    with path.open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write("\n")
