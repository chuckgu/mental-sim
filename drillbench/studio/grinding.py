"""Dry lateral coupon model for Zhang et al., Sensors 20 (2020) 3325, table 2.

A spherical tool sweeps a circular segment. The nominal rim lever arm and a
co-directed feed contribution are explicit assumptions. Neither power nor
spindle torque nor the partition into heat was measured in that table.
"""

from dataclasses import dataclass
from functools import lru_cache
import csv
import math

import numpy as np

from ..atlas import BASE

SOURCE = BASE / "benchmarks/grinding.csv"
CHECK = frozenset({1, 5, 9})
TRAIN = frozenset({2, 3, 4, 6, 7, 8})
RADIUS_MM = 2.0


@dataclass(frozen=True, slots=True)
class Observation:
    id: int
    split: str
    depth_mm: float
    feed_mm_min: float
    rpm: float
    tmax_c: float
    ft_n: float
    fn_n: float


@lru_cache(maxsize=1)
def observations():
    with SOURCE.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(Observation.__annotations__):
            raise ValueError("Invalid grinding table header")
        rows = tuple(
            Observation(int(i), part, *map(float, v)) for i, part, *v in reader
        )
    if (
        len(rows) != len(TRAIN | CHECK)
        or frozenset(r.id for r in rows if r.split == "check") != CHECK
        or frozenset(r.id for r in rows if r.split == "fit") != TRAIN
    ):
        raise ValueError("Frozen grinding split has changed")
    return tuple(sorted(rows, key=lambda r: r.id))


def segment_mm2(radius, depth):
    if not 0 <= depth <= 2 * radius or not (math.isfinite(radius) and radius > 0):
        raise ValueError("Invalid grinding segment")
    h = radius - depth
    return radius**2 * math.acos(h / radius) - h * math.sqrt(
        depth * (2 * radius - depth)
    )


def rate_mm3_s(row):
    return segment_mm2(RADIUS_MM, row.depth_mm) * row.feed_mm_min / 60


def speed_m_s(row, lever_mm=RADIUS_MM):
    return (math.tau * lever_mm * row.rpm + row.feed_mm_min) / 60000


def observed_energy(row, lever_mm=RADIUS_MM):
    """Inferred work/volume, conditional on full geometrical engagement."""
    return row.ft_n * speed_m_s(row, lever_mm) / rate_mm3_s(row)


def factors(depth, feed, rpm):
    return (1.0, math.log(depth / 0.30), math.log(feed / 40), math.log(rpm / 40000))


@dataclass(frozen=True, slots=True)
class GrindingLaw:
    log_energy: tuple
    log_ratio: tuple
    temperature: tuple

    def coupon(self, row):
        """No force or temperature observations are used at prediction time."""
        x = factors(row.depth_mm, row.feed_mm_min, row.rpm)
        u = math.exp(math.sumprod(self.log_energy, x))
        ratio = math.exp(math.sumprod(self.log_ratio, x))
        q = rate_mm3_s(row)
        ft = u * q / speed_m_s(row)
        return dict(
            ft_n=ft,
            fn_n=ratio * ft,
            tmax_c=math.sumprod(self.temperature, x),
            specific_j_mm3=u,
            torque_nm=ft * RADIUS_MM * 1e-3,
            rate_mm3_s=q,
        )


def fit(rows):
    """Fail before forming the design matrix if any held-out row is supplied."""
    rows = tuple(rows)
    if any(r.split != "fit" or r.id not in TRAIN for r in rows):
        raise ValueError("The fit cannot contain an inspection condition")
    rows = tuple(sorted(rows, key=lambda r: r.id))
    if rows != tuple(r for r in observations() if r.id in TRAIN):
        raise ValueError("Expected the six unmodified grinding conditions")
    X = [factors(r.depth_mm, r.feed_mm_min, r.rpm) for r in rows]
    y = [
        [math.log(observed_energy(r)), math.log(r.fn_n / r.ft_n), r.tmax_c]
        for r in rows
    ]
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != 4:
        raise ValueError("Insufficient grinding conditions")
    return GrindingLaw(*(tuple(map(float, c)) for c in coef.T))


@lru_cache(maxsize=1)
def calibrated():
    return fit(r for r in observations() if r.split == "fit")
