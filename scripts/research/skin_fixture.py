"""Synthetic fixtures fixed before comparing to exposure data. No patient images."""

import math
import numpy as np

from drillbench.skin.patch import Patch, Vessel
from drillbench.skin.photons import Beam


def _branch(nodes, total_mm, diameter):
    xyz = np.array(nodes, float)

    def magnitude(scale):
        delta = np.diff(xyz, axis=0) * [scale, scale, 1.0]
        return np.linalg.norm(delta, axis=1).sum()

    lo, hi = 0.0, 4.0
    for _ in range(48):
        m = 0.5 * (lo + hi)
        if magnitude(m) > total_mm:
            hi = m
        else:
            lo = m
    xyz[:, :2] = xyz[0, :2] + (xyz[:, :2] - xyz[0, :2]) * lo
    return Vessel(tuple(map(tuple, xyz)), diameter)


def tree():
    """One trunk and paired bifurcations, all lengths multiples of 0.5 mm."""
    paths = [Vessel(((0.0, -4.0, 0.41), (0.0, 4.0, 0.41)), 0.4)]
    for i, (y, d, z) in enumerate(
        ((-2.6, 0.2, 0.32), (-0.93, 0.25, 0.33), (0.93, 0.3, 0.40), (2.6, 0.15, 0.26))
    ):
        for side in (-1, 1):
            sign = (-1) ** i * side
            paths.append(
                _branch(
                    [
                        (0, y, 0.41),
                        (1.2 * side, y + 0.28 * sign, z),
                        (2.3 * side, y - 0.06 * sign, z - 0.02),
                        (3.6 * side, y - 0.18 * math.copysign(1, y), z + 0.04),
                    ],
                    3.5,
                    d,
                )
            )
            x0, y0, z0 = paths[-1].points_mm[1]
            paths.append(
                _branch(
                    [
                        (x0, y0, z0),
                        (x0 + 0.7 * side, y0 + 0.57 * sign, 0.24),
                        (x0 + 1.2 * side, y0 + 0.74 * sign, 0.20),
                    ],
                    1.5,
                    0.10,
                )
            )
    return tuple(paths)


def field(x, y):
    spot = (x - 2.0) ** 2 + (y + 2.0) ** 2 < 0.5**2
    return np.where(spot, 0.172, np.where(x > 1.0, 0.04, 0.02))


def thickness(x, y):
    return 0.07 + 0.02 * (y > 2.0) - 0.01 * (x < -2.0)


def large(pitch=0.020, dz=0.01):
    return Patch(
        size_mm=(16.0, 16.0),
        pitch_mm=pitch,
        dz_mm=dz,
        epidermis_mm=thickness,
        melanin=field,
        vessels=tree(),
    )


def small(pitch=0.01, dz=None):
    v = Vessel(
        (
            (-0.78, 0.05, 0.30),
            (-0.30, -0.04, 0.28),
            (0.14, -0.015, 0.30),
            (0.80, 0.08, 0.38),
        ),
        0.10,
    )
    return Patch(size_mm=(1.6, 1.6), pitch_mm=pitch, dz_mm=dz, vessels=(v,))


def pulse(diameter=10.0, fluence=6.0):
    return Beam(diameter, fluence)
