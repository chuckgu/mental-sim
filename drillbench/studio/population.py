"""Smooth volume-weighted strut spectrum with explicit unresolved variance."""

from dataclasses import dataclass
from functools import cached_property
import math

from scipy.special import ndtr, ndtri
from .cut import Mechanism
from .fragments import Bin, COARSE_MM, FragmentLaw, Spectrum


@dataclass(frozen=True)
class Population:
    """Lognormal thickness and span, linked by a log-space correlation.

    The reported SDs are dispersion among sample means in PMC8724118,
    Table 2. Their multiplier and the joint distribution are assumptions.
    """

    law: FragmentLaw = FragmentLaw()
    width: float = 2.0
    correlation: float = 0.0

    def __post_init__(self):
        if not (0 < self.width <= 10 and -1 <= self.correlation <= 1):
            raise ValueError("Invalid strut dispersion")

    @cached_property
    def log_diameter(self):
        d, s = self.law.thickness_mm, self.law.spacing_mm
        vx = math.log1p((0.0295 * self.width / d) ** 2)
        vy = math.log1p((0.1321 * self.width / s) ** 2)
        covariance = self.correlation * math.sqrt(vx * vy)
        mu = (math.log(1.5) + 2 * math.log(d) + math.log(s) - vx - 0.5 * vy) / 3
        sigma = math.sqrt(max(0.0, (4 * vx + vy + 4 * covariance) / 9))
        return mu, sigma

    @cached_property
    def struts(self):
        # If log(D) ~ N(mu,s²), weighting by D³ shifts its mean by 3s².
        mu, s = self.log_diameter
        if s < 1.0e-12:
            return ((math.exp(mu), 1.0),)
        m = mu + 3 * s * s
        under = float(ndtr((math.log(COARSE_MM) - m) / s))
        cdf = (0.0, under * 0.5, under, (1.0 + under) * 0.5, 1.0)
        groups = []
        for lo, hi in zip(cdf, cdf[1:]):
            if hi == lo:
                continue
            # Harmonic diameter of a quantile bin preserves surface per
            # released volume (6/D) as well as the exact coarse share.
            a, b = ndtri(lo), ndtri(hi)
            if a + s >= 0:
                integral = ndtr(-a - s) - ndtr(-b - s)
            else:
                integral = ndtr(b + s) - ndtr(a + s)
            size = math.exp(m - 0.5 * s * s) * (hi - lo) / integral
            groups.append((float(size), hi - lo))
        return tuple(groups)

    def spectrum(self, layer, nominal_um, *, impact_um=0.0, plate_mm=0.0):
        base = self.law.spectrum(
            layer, nominal_um, impact_um=impact_um, plate_mm=plate_mm
        )
        parts = []
        for group in base.bins:
            if group.mode == Mechanism.STRUT:
                parts.extend(
                    Bin(group.mode, d, w * group.volume_fraction)
                    for d, w in self.struts
                )
            else:
                parts.append(group)
        return Spectrum(tuple(parts))
