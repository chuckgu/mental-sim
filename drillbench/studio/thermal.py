"""Thermal accounting shared by M1 and the dry grinding comparison.

The moving half-space source is a coupon approximation. It does not set
the temperature field of the virtual tissue circuit.
"""

from dataclasses import dataclass
import math

import numpy as np

from .contact_law import quadrature
from .cut import GRAIN_KG_M3, Layer
from .fragments import FragmentLaw
from .material import REFERENCE_CORTEX

# Bovine material parameters in PMC3758796, sections on FETM and Table 3.
HEAT_CAPACITY = 2050 * 516 * 1.0e-9  # J/(mm^3 K)
CONDUCTIVITY = 0.55 * 0.001  # W/(mm K)
DIFFUSIVITY = CONDUCTIVITY / HEAT_CAPACITY
AMBIENT = 23.0
# Transfer assumptions. Fracture energy of Materials 2022 15 6414, table 1.
GC = 860.0e-6  # J/mm²
BONE_SHARE = 0.15
SLIP = 0.025


def partition(work_j, kinetic_j, surface_mm2):
    """Irreversible fracture and remainder as heat. All inputs nonnegative."""
    if (
        not all(map(math.isfinite, (work_j, kinetic_j, surface_mm2)))
        or not 0 <= kinetic_j <= work_j
        or surface_mm2 < 0
    ):
        raise ValueError("Invalid energy partition")
    remainder = work_j - kinetic_j
    fracture = min(GC * surface_mm2, remainder)
    return fracture, remainder - fracture


@dataclass(frozen=True, slots=True)
class HeatSource:
    watts: float
    sigma_x: float
    sigma_y: float
    feed: float

    def rise(self, times, depth_mm, *, start=None, stop=None, cooling_s=0.0, order=128):
        """Gaussian surface heating of a semi-infinite solid.

        A moving heat centroid crosses the sensor at time zero. An adiabatic
        image source doubles the free-space Green function. Square-root time
        quadrature resolves near-surface heating. cooling_s is a first order
        distributed sink in 1/s, set to zero for the dry reference.
        """
        if not (
            self.watts >= 0
            and min(self.sigma_x, self.sigma_y) > 0
            and depth_mm >= 0
            and self.feed >= 0
            and cooling_s >= 0
        ):
            raise ValueError("Invalid heat source")
        start = -10.0 / self.feed if start is None else start
        stop = 10.0 / self.feed if stop is None else stop
        if stop <= start:
            raise ValueError("Invalid heat interval")
        t = np.asarray(times, dtype=float).reshape(-1, 1)
        x, w = quadrature(order)
        lo = np.sqrt(np.maximum(t - stop, 0.0))
        hi = np.sqrt(np.maximum(t - start, 0.0))
        s = lo + x * (hi - lo)
        tau = s * s
        diffusion = 2 * DIFFUSIVITY * tau
        xx = self.sigma_x**2 + diffusion
        yy = self.sigma_y**2 + diffusion
        dy = (t - tau) * self.feed
        # d(tau)=2s ds cancels the singular sqrt(tau) in the denominator.
        exponent = (
            -0.5 * (dy * dy / yy + depth_mm**2 / np.maximum(diffusion, 1.0e-30))
            - cooling_s * tau
        )
        kernel = np.exp(exponent) / np.sqrt(2 * DIFFUSIVITY * xx * yy)
        scale = 4 * self.watts / (HEAT_CAPACITY * math.tau**1.5)
        return scale * (hi - lo).ravel() * (kernel @ w)


def dry_source(patch, law, share=BONE_SHARE):
    """One second of steady abrasion. Sensor location never enters heat_j."""
    if not 0 <= share <= 1 or np.max(patch.bite_um) >= 10 or patch.feed[1] <= 0:
        raise ValueError("Expected lateral dry abrasion")
    u, k, rub = law.fields(patch.bite_um, patch.surface_m_s)
    ft = u * patch.rate / patch.surface_m_s + rub * patch.area
    supply = ft * (
        patch.surface_m_s
        + 0.001 * ((patch.tangent + k[:, None] * patch.outward) @ patch.feed)
    )
    # Volume quadrature uses local h. The coupon contains a cortical matrix
    # and no struts. All nine literature coupons are in the abrasion regime.
    spectrum = FragmentLaw()

    def area(bite):
        return sum(
            6 * b.volume_fraction / b.diameter_mm
            for b in spectrum.spectrum(Layer.CORTEX, bite).bins
        )

    area_density = np.fromiter(map(area, patch.bite_um), float)
    solid = REFERENCE_CORTEX * patch.rate
    surface = solid * area_density
    speed = (
        patch.feed[None, :] * 0.001 + SLIP * patch.surface_m_s[:, None] * patch.tangent
    )
    kinetic = 0.5 * GRAIN_KG_M3 * 1e-9 * solid * np.einsum("ij,ij->i", speed, speed)
    fracture = np.minimum(supply - kinetic, GC * surface)
    heat = supply - kinetic - fracture
    thermal = float(heat.sum())
    # Compute moments in the horizontal coordinates of the 2 mm ball.
    xy = 2.0 * patch.outward[:, :2]
    weights = heat / thermal
    sigma = np.sqrt(weights @ ((xy - weights @ xy) ** 2))
    energy = dict(
        dt_s=1.0,
        heat_j=thermal,
        fracture_j=float(fracture.sum()),
        kinetic_j=float(kinetic.sum()),
    )
    return HeatSource(
        thermal * share, float(sigma[0]), float(sigma[1]), float(patch.feed[1])
    ), energy
