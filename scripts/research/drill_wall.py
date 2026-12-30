"""Independent slab cooling control with a Robin boundary on the outer face."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import brentq

from drillbench.studio.drill_heat import Domain, Spec, Bath
from drillbench.studio.thermometry import PROPERTIES, Tissue

BONE = PROPERTIES[Tissue.CORTICAL]


@lru_cache(maxsize=16)
def modes(bi, count):
    # The shifted root stays bracketed even for large Biot numbers.
    def root(m):
        def boundary(u):
            return (m * math.pi + u) * math.sin(u) - bi * math.cos(u)

        return m * math.pi + brentq(boundary, 0.0, math.pi * 0.5)

    return np.array([root(m) for m in range(count)])


def solution(length, pitch, h, t):
    """Temperatures at the insulated plane and averaged over its adjacent cell."""
    if not (0 < pitch <= length and h > 0 and t.ndim == 1 and np.min(t) > 0):
        raise ValueError("Invalid plate")
    bi = h * 1.0e-3 * length / BONE.conductivity
    fo = BONE.diffusivity_mm2_s * t / length**2
    count = 1 + math.ceil(math.sqrt(40.0 / float(fo.min())) / math.pi)
    x = modes(bi, count)
    a = 4 * np.sin(x) / (2 * x + np.sin(2 * x))
    weights = np.array([a, a * np.sinc(x * pitch / (np.pi * length))]).T
    theta = np.empty((len(t), 2))
    for j in range(0, len(t), 1024):
        theta[j : j + 1024] = np.exp(-np.outer(fo[j : j + 1024], x * x)) @ weights
    return (25.0 + 12.0 * theta).T


def slab(n, depth, h, dt):
    # Dirichlet reservoir on the other side of a film with coefficient h.
    shape = (1, 1, math.ceil(depth * n))
    spec = Spec(bath=Bath(h, 0.0, 0.0), other_to_water=0.0, free_water=0.0)
    d = Domain.from_layers(np.full(shape, 2), 1 / n, spec)
    d.left[0, 0, -1] = depth * n - (shape[-1] - 1)
    steps, samples = d.cool(20.0, dt)
    t = np.arange(1, len(steps) + 1) * steps[0]
    wall, cell = solution(depth, 1 / n, h, t)
    error = np.abs(samples[:, 0] - wall)
    i = int(np.argmax(error))
    q = d.ledger()
    return dict(
        depth_mm=depth,
        h_w_m2k=h,
        n=n,
        step_s=dt,
        samples=len(t),
        max_face_error_c=float(error[i]),
        at_s=float(t[i]),
        exact_c=float(wall[i]),
        measured_c=float(samples[i, 0]),
        max_cell_error_c=float(np.abs(samples[:, 0] - cell).max()),
        energy_relative=abs(q["error_j"]) / q["to_air_j"],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = []
    for n in (3, 6):
        for depth in (0.5, 1.0, 2.0):
            batch = [
                slab(n, depth, h, dt)
                for h in (1000.0, 3000.0, 10000.0, 30000.0)
                for dt in (0.002, 0.001)
            ]
            print(
                n,
                depth,
                *[
                    max(r[k] for r in batch)
                    for k in ("max_face_error_c", "max_cell_error_c", "energy_relative")
                ],
            )
            rows.extend(batch)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
