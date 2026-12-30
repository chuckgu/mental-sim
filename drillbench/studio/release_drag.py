"""Dilute mineral release in two still media. No suction, walls or stirring."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import hyp2f1

from .cut import GRAIN_KG_M3
from .saline import GRAVITY, MU, RHO


@dataclass(frozen=True, slots=True)
class Medium:
    rho: float  # kg/m³
    mu: float  # Pa s

    def __post_init__(self):
        if not (0 < self.rho < math.inf and 0 < self.mu < math.inf):
            raise ValueError("Expected positive density and viscosity")

    @property
    def nu(self):
        return 1.0e6 * self.mu / self.rho  # mm²/s


# Air at 25 C, 1 atm. See the source and applicability limits in WATER.md.
AIR = Medium(1.184, 1.849e-5)
SALINE = Medium(RHO, MU)
POWER = 0.687
DRAG = 0.44


def travel(speed_mm_s, diameter_mm, medium):
    """Integrated excess displacement until slip tends to zero without gravity."""
    v, d = np.broadcast_arrays(
        np.asarray(speed_mm_s, float), np.asarray(diameter_mm, float)
    )
    if not np.all(np.isfinite(v) & (v >= 0) & np.isfinite(d) & (d > 0)):
        raise ValueError("Invalid initial speed or grain size")
    re = v * d / medium.nu
    lo = np.minimum(re, 1000.0)
    n = 1.0 / POWER
    # Integral from zero to Re of 24/(Cd Re) dRe, split at Re=1000.
    viscous = lo * hyp2f1(1.0, n, n + 1.0, -0.15 * lo**POWER)
    inertial = 24.0 / DRAG * np.log(np.maximum(re / 1000.0, 1.0))
    return GRAIN_KG_M3 * d / (18.0 * medium.rho) * (viscous + inertial)


def horizontal(speed_mm_s, diameter_mm, medium, *, gravity=GRAVITY):
    """Independent time integration of a horizontal shot under gravity.

    The terminal event gives a bound on the horizontal tail, even while
    settling continues. The vertical distance is not a stopping distance.
    """
    v, d = float(speed_mm_s), float(diameter_mm)
    if not (0 <= v < math.inf and 0 < d < math.inf and 0 <= gravity < math.inf):
        raise ValueError("Invalid control")
    if v == 0.0:
        return 0.0
    tau = GRAIN_KG_M3 * d * d / (18.0e6 * medium.mu)
    fall = gravity * tau * (1.0 - medium.rho / GRAIN_KG_M3)

    def step(t, y):
        u, w, _ = y
        re = math.hypot(u, w) * d / medium.nu
        rate = 1.0 + 0.15 * re**POWER if re < 1000.0 else DRAG * re / 24.0
        return -u * rate, fall - w * rate, tau * u

    def tiny(t, y):
        return y[0] - 1.0e-10 * v

    tiny.terminal = True
    run = solve_ivp(
        step,
        [0.0, 25.0],
        [v, 0.0, 0.0],
        method="DOP853",
        events=tiny,
        rtol=1.0e-10,
        atol=[v * 1.0e-13, max(1.0, abs(fall)) * 1.0e-13, v * tau * 1.0e-13],
    )
    if run.status != 1:
        raise RuntimeError("Unresolved horizontal tail")
    return float(run.y[2, -1])
