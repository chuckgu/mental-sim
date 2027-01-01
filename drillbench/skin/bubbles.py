"""Residual voids in previously boiling tissue.

A water mass in the enthalpy equation and a residual void volume are
different quantities. The latter is an optical hypothesis. Voids are
stationary, isolated and identical spheres, with no absorption of their
own. Their cross sections add to the host scattering coefficient.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@dataclass(frozen=True)
class Scattering:
    scattering_cm: float
    efficiency: float
    g: float
    quantiles: np.ndarray


@dataclass(frozen=True)
class Bubbles:
    """One fixed void population per voxel with a history of vaporisation."""

    radius_um: float = 0.5
    fraction: float = 0.01

    def __post_init__(self):
        if not (0 < self.radius_um < math.inf and 0 <= self.fraction < 1):
            raise ValueError("Expected a positive radius and a void fraction in [0,1)")

    def at(self, wavelength_nm):
        q, g, quantiles = _sphere(self.radius_um, wavelength_nm)
        # 3 phi/(4 pi r³) spheres per volume, each with cross section pi r² Q.
        mu = 1e4 * 3 * self.fraction * q / (4 * self.radius_um)
        return Scattering(mu, q, g, quantiles)


@lru_cache(maxsize=96)
def _sphere(radius_um, wavelength_nm):
    """Real-index Lorenz–Mie series. Return Qsca, g and inverse CDF of cos(theta).

    The phase function is unpolarised. The series and its analytic angular
    moments are checked against normalisation by angular quadrature here.
    """
    from scipy.special import spherical_jn, spherical_yn

    if not 0 < wavelength_nm < math.inf:
        raise ValueError("Expected a positive wavelength")
    host = 1.37
    m = 1.0 / host
    x = 2 * np.pi * host * radius_um * 1e3 / wavelength_nm
    if not 1.0e-4 <= x <= 100:
        raise ValueError("Void size parameter outside the resolved Mie range")
    n = np.arange(1, 1 + math.ceil(x + 4 * x ** (1 / 3) + 2))

    def radial(k, z):
        y = k(n, z)
        return z * y, y + z * k(n, z, derivative=True)

    u, du = radial(spherical_jn, m * x)
    v, dv = radial(spherical_jn, x)
    w, dw = radial(spherical_yn, x)
    xi, dxi = v + 1j * w, dv + 1j * dw
    a = (m * u * dv - v * du) / (m * u * dxi - xi * du)
    b = (u * dv - m * v * du) / (u * dxi - m * xi * du)
    weight = 2 * n + 1
    q = 2 * (weight @ (abs(a) ** 2 + abs(b) ** 2)) / x**2
    cross = a[:-1] * a[1:].conj() + b[:-1] * b[1:].conj()
    coupling = weight / (n * (n + 1))
    g = (
        4
        / (q * x**2)
        * ((n * (n + 2) / (n + 1))[:-1] @ cross.real + coupling @ (a * b.conj()).real)
    )

    # Resolve the narrow forward lobe on a uniform angle grid. The
    # integral is over cosine, so there is no additional sin(theta).
    mu = -np.cos(np.linspace(0, np.pi, 16385))
    s1 = np.zeros_like(mu, dtype=complex)
    s2 = np.zeros_like(s1)
    prev, pi = np.zeros_like(mu), np.ones_like(mu)
    for k, p, r in zip(n, a * coupling, b * coupling):
        tau = k * mu * pi - (k + 1) * prev
        s1 += p * pi + r * tau
        s2 += p * tau + r * pi
        prev, pi = pi, ((2 * k + 1) * mu * pi - (k + 1) * prev) / k
    density = (abs(s1) ** 2 + abs(s2) ** 2) * 0.5
    mass = 0.5 * (density[1:] + density[:-1]) * np.diff(mu)
    cdf = np.r_[0.0, np.cumsum(mass)]
    if not math.isclose(cdf[-1], 0.5 * q * x**2, rel_tol=5e-5):
        raise ArithmeticError("Under-resolved void phase function")
    cdf /= cdf[-1]
    u = np.linspace(0, 1, 16385)
    quantiles = np.interp(u, cdf, mu).astype(np.float32)
    if abs(np.trapezoid(quantiles, u) - g) > 1e-4:
        raise ArithmeticError("Under-resolved void sampling table")
    quantiles.flags.writeable = False
    return float(q), float(g), quantiles
