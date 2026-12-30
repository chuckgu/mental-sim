"""Analytic controls for the submerged research fixture. See WATER.md."""

import math

import numpy as np
from scipy.optimize import brentq

from .cut import GRAIN_KG_M3

RHO = 1005.0  # kg/m³
MU = 1.0e-3  # Pa s
NU = MU / RHO * 1.0e6  # mm²/s
GRAVITY = 9810.0  # mm/s²
MARROW_DENSITY = 980.0
MARROW_DIAMETER = 0.100
IRRIGATION = 170.0  # mL/min
DISK_INFLOW = 0.884474


def _check(*values, positive=()):
    if not all(math.isfinite(v) and v >= 0 for v in values) or not all(
        math.isfinite(v) and v > 0 for v in positive
    ):
        raise ValueError("Invalid fluid parameters")


def terminal_mm_s(diameter_mm, density=GRAIN_KG_M3):
    """Signed downward terminal speed, with buoyancy and spherical drag."""
    _check(positive=(diameter_mm, density))
    weight = GRAVITY * abs(density - RHO) / density
    if weight == 0:
        return 0.0
    # 1e6 converts d² from mm² to m² in the inverse relaxation time.
    beta = 18.0e6 * MU / (density * diameter_mm**2)

    def residual(v):
        re = v * diameter_mm / NU
        cd_re = 24 * (1 + 0.15 * re**0.687) if re < 1000 else 0.44 * re
        return beta * v * cd_re / 24 - weight

    return math.copysign(brentq(residual, 0, weight / beta), density - RHO)


def reach_mm(ml_min, diameter_mm, *, wall=False, density=GRAIN_KG_M3):
    """Ideal hemispherical or spherical sink balancing slip, no background current."""
    _check(ml_min)
    speed = abs(terminal_mm_s(diameter_mm, density))
    if not speed:
        raise ValueError("No finite neutral-slip reach")
    return math.sqrt((ml_min * 1000 / 60) / ((2 if wall else 4) * math.pi * speed))


def pump_ml_min(rpm, radius_mm):
    """One face of an unconfined, laminar rotating disk."""
    _check(rpm, positive=(radius_mm,))
    omega = math.tau * rpm / 60
    return DISK_INFLOW * math.sqrt(NU * omega) * math.pi * radius_mm**2 * 0.06


def mix(initial, rate_mm3_s, volume_mm3, ml_min, dt_s):
    """Exact update of a well mixed control volume with constant source and flow."""
    _check(initial, rate_mm3_s, ml_min, dt_s, positive=(volume_mm3,))
    q = ml_min * 1000 / 60
    if not q:
        return initial + rate_mm3_s * dt_s / volume_mm3
    flush = -math.expm1(-dt_s * q / volume_mm3)
    return initial * (1 - flush) + flush * rate_mm3_s / q


def transmission(length_mm, volume_mm3, suspended_mm3, diameter_mm, efficiency=2.0):
    """Independent-sphere extinction for the suspended component only."""
    _check(length_mm, efficiency, positive=(volume_mm3,))
    v = np.asarray(suspended_mm3, float)
    d = np.asarray(diameter_mm, float)
    if v.shape != d.shape or not (
        np.isfinite(v).all()
        and np.isfinite(d).all()
        and (v >= 0).all()
        and (d > 0).all()
    ):
        raise ValueError("Invalid cloud")
    return math.exp(-1.5 * efficiency * (v / d).sum() * length_mm / volume_mm3)
