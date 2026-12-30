"""Resistive 460 kHz materials and finite phase-change budgets in SI units.

The inputs are for numerical experiments only. No patient-specific values.
"""

import math
import numpy as np

from .thermometry import PROPERTIES, Tissue

HZ = 460_000.0
SALINE_S_M = 1.45  # 25 °C, constant. No temperature correction inferred.
FAT_S_M = 0.04373296304
DRY_RATIO = 1.0e-4
LATENT_J_MG = 2.2564  # NISTIR 5078 Table 1, 100 °C
FAT_VARIANTS = (FAT_S_M, 0.025, 0.078)

# IT'IS 4.1, broad-band dispersion at HZ. Use scripts.research.dispersion
# with the original database to recompute them. WATER here is the CSF pocket.
_CONDUCTIVITY = {
    Tissue.WATER: 2.000004820,
    Tissue.BLOOD: 0.7423306517,
    Tissue.VESSEL: 0.3235858969,
    Tissue.LIGAMENT: 0.3906124845,
    Tissue.NERVE: 0.1089953804,
    Tissue.DURA: 0.5025191185,
    Tissue.FAT: FAT_S_M,
    Tissue.CORTICAL: 0.02200452524,
    Tissue.CANCELLOUS: 0.08644352966,
}


def tissue_table(fat_s_m=FAT_S_M):
    if not math.isfinite(fat_s_m) or fat_s_m <= 0:
        raise ValueError("Invalid adipose conductivity")
    table = np.zeros(len(Tissue))
    for i, v in _CONDUCTIVITY.items():
        table[i] = v
    table[Tissue.FAT] = fat_s_m
    return table


def _labels(a):
    z = np.asarray(a)
    if z.dtype.kind not in "iu" or np.any((z < 0) | (z >= len(Tissue))):
        raise ValueError("Unknown material")
    return z


def conductivity_map(labels, saline, blood, *, fat_s_m=FAT_S_M, dry=None):
    """Blood is an assumed parallel volume mixture in the free carrier only."""
    labels = _labels(labels)
    wet, c = np.asarray(saline), np.asarray(blood)
    if (
        wet.dtype != bool
        or wet.shape != labels.shape
        or c.shape != labels.shape
        or c.dtype.kind not in "fiu"
        or np.any(wet & (labels != 0))
        or not np.all((c >= 0) & (c <= 1))
    ):
        raise ValueError("Invalid fluid composition or material overlap")
    table = tissue_table(fat_s_m)
    out = table[labels]
    out[wet] = SALINE_S_M + (table[Tissue.BLOOD] - SALINE_S_M) * c[wet]
    if dry is not None:
        mask = np.asarray(dry)
        if mask.dtype != bool or mask.shape != labels.shape:
            raise ValueError("Invalid dry mask")
        out[mask] *= DRY_RATIO
    return out


def full_latent(labels, pitch_mm):
    """Maximum local vaporization budget for stationary voxels, in joules.

    Water mass fractions are assumptions. No hydration by diffusion.
    The saline volume is accounted for on the carrier, not in this table.
    """
    labels = _labels(labels)
    if not (math.isfinite(pitch_mm) and pitch_mm > 0):
        raise ValueError("Invalid material spacing")
    table = np.zeros(len(Tissue))
    for medium, p in PROPERTIES.items():
        water = 0.65
        if medium in (Tissue.FAT, Tissue.CORTICAL):
            water = 0.15
        elif medium in (Tissue.WATER, Tissue.BLOOD):
            water = 1.0
        table[medium] = water * p.density * 1.0e-3 * pitch_mm**3 * LATENT_J_MG
    return table[labels]
