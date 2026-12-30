"""Controlled transport perturbations with exactly the same mechanical source."""

from dataclasses import dataclass, replace
import numpy as np

from .cloud import release, MINERAL
from .cut import GRAIN_KG_M3, Mechanism
from .saline import MARROW_DENSITY
from .thermal import GC, SLIP


@dataclass(frozen=True, slots=True)
class Variation:
    slip: float = SLIP
    small_um: float = 15.0
    large_um: float = 55.0
    small_share: float = 0.65
    marrow_density: float = MARROW_DENSITY

    def __post_init__(self):
        if not (
            SLIP <= self.slip <= 1
            and 0.0 < self.small_um < self.large_um <= 250.0
            and 0.0 < self.small_share < 1.0
            and 930.0 <= self.marrow_density <= 1030.0
        ):
            raise ValueError("Invalid sensitivity case")


VARIATIONS = {
    "base": Variation(),
    "slip-0.10": Variation(slip=0.10),
    "slip-0.50": Variation(slip=0.50),
    "slip-1.00": Variation(slip=1.0),
    "sizes-half": Variation(small_um=7.5, large_um=27.5),
    "sizes-double": Variation(small_um=30.0, large_um=110.0),
    "small-35": Variation(small_share=0.35),
    "small-85": Variation(small_share=0.85),
    "marrow-930": Variation(marrow_density=930.0),
    "marrow-1030": Variation(marrow_density=1030.0),
}


def vary(trial, variation):
    """Vary paired abrasion bins, conserving volume per accepted interval.

    Keep feed velocity and all non-abrasion sizes. Repartition the same work
    for the altered packet velocities and surface areas. No thermal feedback.
    """
    s = trial.samples
    p = trial.parcels
    source = release(trial, marrow_density=variation.marrow_density)
    v = source.velocity_mm_s.copy()
    d = source.diameter_mm.copy()
    volume = source.volume_mm3.copy()
    ids = np.flatnonzero(source.phase == MINERAL)
    t = np.repeat(np.arange(len(s)), np.diff(s["parcel_end"], prepend=0))
    if variation.slip != SLIP:
        if trial.world.grid.mill.ejection_fraction != SLIP:
            raise ValueError("Non-reference ejection")
        feed = s["velocity_mm_s"][t]
        v[ids] = feed + (v[ids] - feed) * (variation.slip / SLIP)
    fine = p["mode"] == Mechanism.ABRASION
    a = np.flatnonzero(fine & (p["diameter_mm"] == 0.015))
    b = np.flatnonzero(fine & (p["diameter_mm"] == 0.055))
    if not (
        np.array_equal(a + 1, b)
        and np.array_equal(t[a], t[b])
        and np.array_equal(p["layer"][a], p["layer"][b])
    ):
        raise ValueError("Mismatched paired abrasion bins")
    x, y = ids[a], ids[b]
    if variation.small_um != 15.0 or variation.large_um != 55.0:
        d[x], d[y] = variation.small_um * 0.001, variation.large_um * 0.001
    if variation.small_share != 0.65:
        available = volume[x] + volume[y]
        volume[x] = available * variation.small_share
        volume[y] = available - volume[x]
    result = replace(source, velocity_mm_s=v, diameter_mm=d, volume_mm3=volume)

    def add(values):
        return np.bincount(t, weights=values, minlength=len(s))

    base = add(p["volume_mm3"])
    if not np.allclose(base, add(volume[ids]), rtol=1.0e-12, atol=1.0e-14):
        raise RuntimeError("Packet redistribution changed the removal history")
    work = s["fracture_j"] + s["heat_j"] + s["kinetic_j"]
    ke = add(0.5 * GRAIN_KG_M3 * 1.0e-15 * volume[ids] * np.sum(v[ids] ** 2, axis=1))
    if np.any(ke > work + 1.0e-12):
        raise ValueError("Insufficient work to accelerate the grains")
    fracture = np.minimum(work - ke, GC * add(6.0 * volume[ids] / d[ids]))
    heat = work - ke - fracture
    return result, dict(
        kinetic_j=float(ke.sum()),
        fracture_j=float(fracture.sum()),
        heat_j=float(heat.sum()),
        max_residual_j=float(abs(work - ke - fracture - heat).max()),
    )
