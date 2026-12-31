"""Surface heating of a 0.171 mm slab under a constant mean rubbing flux.

Closed form response in SI units. A location on the same membrane has to
remain in the patch. No temperature or score is passed back into a task.
"""

import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcx

from .dura_edge import WALL, MU
from .thermometry import PROPERTIES, Tissue

MAT = PROPERTIES[Tissue.DURA]
L = WALL * 1e-3
K = MAT.conductivity
ALPHA = K / (MAT.density * MAT.heat_capacity)
T0 = 37.0
ENV = 25.0
MARK = 43.0
AIR = 10.0
WATER = 3103.0
FILMS = (AIR, 518.0, WATER, 6235.0)
SHARES = (1.0, 0.5, 0.1)


@lru_cache(maxsize=16)
def _modes(h, back):
    """Robin at the tool, zero flux or zero temperature rise at the rear."""
    bi = h * L / K
    if back:

        def fun(r):
            return r * math.cos(r) + bi * math.sin(r)
    else:

        def fun(r):
            return r * math.sin(r) - bi * math.cos(r)

    offset = 0.5 if back else 0.0
    roots = np.array(
        [
            brentq(
                fun, (j + offset) * math.pi, (j + offset + 0.5) * math.pi, xtol=1e-15
            )
            for j in range(20)
        ]
    )
    return roots**2, 2 / (roots**2 + bi**2 + bi)


def resistance(time_s, h, back=False):
    """Surface rise per W/m² net step with initial cooling subtracted."""
    if not 0 <= time_s < math.inf or not 0 < h < math.inf or type(back) is not bool:
        raise ValueError("Invalid dwell, film coefficient or rear boundary")
    if time_s == 0:
        return 0.0
    fo = ALPHA * time_s / L**2
    # Below this point the first rear reflection is O(exp(-1/Fo)).
    # The half-space Robin solution avoids subtracting a long modal tail.
    if fo <= 0.02:
        x = h * math.sqrt(ALPHA * time_s) / K
        if x < 1e-6:
            return (2 * x / math.sqrt(math.pi) - x * x) / h
        return float((1 - erfcx(x)) / h)
    rates, weights = _modes(h, back)
    steady = 1 / (h + back * K / L)
    return float(steady - L / K * (weights @ np.exp(-fo * rates)))


def threshold_flux(time_s, h, back=False):
    """Tissue-side input needed at a given dwell to reach 43 degrees C."""
    if time_s <= 0:
        raise ValueError("Positive exposure required")
    return h * (T0 - ENV) + (MARK - T0) / resistance(time_s, h, back)


def time43(flux, h, back=False):
    """First crossing time in s. None means no crossing at constant load."""
    if not 0 <= flux < math.inf or not 0 < h < math.inf or type(back) is not bool:
        raise ValueError("Invalid surface heat input")
    if flux <= h * (MARK - ENV) + back * (MARK - T0) * K / L:
        return None
    net = flux - h * (T0 - ENV)
    slow = _modes(h, back)[0][0]

    def delta(t):
        return net * resistance(t, h, back) - (MARK - T0)

    return brentq(delta, 0.0, 50 * L**2 / (ALPHA * slow), xtol=1.0e-16)


def time_range(pair, mu, h, share=1.0, back=False):
    """Two independent endpoints, ordered by increasing heat flux."""
    if not 0 <= share <= 1 or mu not in MU:
        raise ValueError("Invalid tissue share or sliding coefficient")
    return [
        time43(share * mu * pair[tag]["flux_per_mu_w_m2"], h, back)
        for tag in ("low", "high")
    ]


def heating(pair):
    return [
        dict(
            mu=mu,
            h=h,
            share=share,
            held_back=back,
            time_s=time_range(pair, mu, h, share, back),
        )
        for mu in MU
        for h in FILMS
        for share, back in ((1.0, False), (0.5, False), (0.1, False), (1.0, True))
    ]
