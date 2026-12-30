"""Weighted material packets. Counts and diameters never redefine issued volume."""

from dataclasses import dataclass

import numpy as np

from .cut import GRAIN_KG_M3, PHASE_INTERFACE
from .lamina import TOP
from .saline import MARROW_DENSITY, MARROW_DIAMETER, GRAVITY, RHO, NU

MINERAL, MARROW = 0, 1
SUSPENDED, DEPOSITED, ASPIRATED, EXITED = 0, 1, 2, 3


@dataclass(frozen=True, slots=True)
class Source:
    time_s: np.ndarray
    position_mm: np.ndarray
    velocity_mm_s: np.ndarray
    diameter_mm: np.ndarray
    density: np.ndarray
    volume_mm3: np.ndarray
    phase: np.ndarray

    def __post_init__(self):
        n = self.time_s.size
        for x, dims in (
            (self.time_s, (n,)),
            (self.position_mm, (n, 3)),
            (self.velocity_mm_s, (n, 3)),
            (self.diameter_mm, (n,)),
            (self.density, (n,)),
            (self.volume_mm3, (n,)),
            (self.phase, (n,)),
        ):
            if x.shape != dims or not np.isfinite(x).all():
                raise ValueError("Invalid source")
        if (
            np.any(self.time_s < 0)
            or np.any(np.diff(self.time_s) < 0)
            or np.any(self.diameter_mm <= 0)
            or np.any(self.density <= 0)
            or np.any(self.volume_mm3 < 0)
            or not np.isin(self.phase, (MINERAL, MARROW)).all()
        ):
            raise ValueError("Invalid source properties")

    def end(self, t):
        return int(np.searchsorted(self.time_s, t + 1.0e-8, side="right"))

    @property
    def critical_pa(self):
        # Soulsby-Whitehouse critical Shields number, assumed non-cohesive.
        d = self.diameter_mm
        excess = abs(self.density - RHO)
        scale = d * np.cbrt(GRAVITY * excess / (RHO * NU**2))
        theta = 0.3 / (1.0 + 1.2 * scale) + 0.055 * (1.0 - np.exp(-0.02 * scale))
        return theta * excess * GRAVITY * d * 1.0e-6


def release(trial, *, marrow_density=MARROW_DENSITY, marrow_diameter=MARROW_DIAMETER):
    """Read the original /2 offsets and supplemental pore-collapse release once."""
    if trial.summary["emissions"] != PHASE_INTERFACE:
        raise ValueError("Expected drillbench.cut/2")
    s = trial.samples
    rows = []
    for key, packets in (
        ("parcel_end", trial.parcels),
        ("marrow_end", trial.marrow),
        ("pore_end", trial.pore),
    ):
        mineral = key == "parcel_end"
        n = len(packets)
        if s[key][-1] != n or np.any(np.diff(s[key]) < 0):
            raise ValueError("Invalid emission offsets")
        # Fluid time starts with the *end* of the accepted cut interval.
        ticks = np.repeat(np.arange(len(s)), np.diff(s[key], prepend=0))
        rows.append(
            (
                s["time_s"][ticks],
                packets["position_mm"] - TOP,
                packets["velocity_mm_s"] if mineral else s["velocity_mm_s"][ticks],
                packets["diameter_mm"] if mineral else np.full(n, marrow_diameter),
                np.full(n, GRAIN_KG_M3 if mineral else marrow_density),
                packets["volume_mm3"],
                np.full(n, MINERAL if mineral else MARROW, dtype=np.int32),
            )
        )
    columns = [np.concatenate(c) for c in zip(*rows)]
    order = columns[0].argsort(kind="stable")
    return Source(*(x[order] for x in columns))


@dataclass(frozen=True, slots=True)
class Balance:
    released: float
    suspended: float
    deposited: float
    aspirated: float
    exited: float

    @property
    def relative(self):
        return abs(
            self.released
            - self.suspended
            - self.deposited
            - self.aspirated
            - self.exited
        ) / max(1.0e-15, self.released)


def account(phase, status, volume):
    """Independent FP64 total and compartment sums over all issued parcels."""
    if (
        phase.shape != status.shape
        or status.shape != volume.shape
        or not np.isin(phase, (0, 1)).all()
        or not np.isin(status, (0, 1, 2, 3)).all()
        or not np.isfinite(volume).all()
        or np.any(volume < 0)
    ):
        raise ValueError("Dropped or invalid packet")
    totals = np.bincount(phase * 4 + status, weights=volume, minlength=8).reshape(2, 4)
    return tuple(
        Balance(float(volume[phase == i].sum()), *map(float, totals[i])) for i in (0, 1)
    )
