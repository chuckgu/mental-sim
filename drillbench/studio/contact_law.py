"""Surface quadrature for a ball cutter and the local M1 contact law.

Outward is the unit normal from tool to stock. Feed and radius use mm,
slip uses m/s and work per unit bulk volume uses J/mm³. All forces below
are on the tool. Reference observations are absent from this module.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import numpy as np
from ..atlas import BASE


FROZEN = BASE / "benchmarks/local-force.json"
FORCE_SET = BASE / "benchmarks/force-set.json"
# Dry diamond wheel: effective edge count is unknown. Use the same proxy as
# the default fixture and expose the alternative counts in extrapolations.
EFFECTIVE_EDGES = 4
# Lowest surface speed on the support of the six training caps. The
# coefficient continuation, never the velocity in dQ/v, can be bounded here.
TRAIN_SPEED_MIN = math.tau * (2.0 - 0.4) * 20000.0 / 60000.0


@dataclass(frozen=True, slots=True)
class LocalLaw:
    u_ref: float
    size_exp: float
    speed_exp: float
    normal_ratio: float
    rub_mpa: float
    ratio_speed_exp: float = 0.0
    ratio_size_exp: float = 0.0
    speed_floor: float = TRAIN_SPEED_MIN

    def fields(self, bite_um, surface_m_s):
        """Local removal work, load ratio, sliding shear traction (N/mm²).

        Finite low-speed and zero-bite continuations are explicit hypotheses.
        Beyond the orthogonal-cutting size scale continue with 1/h resistance.
        """
        h = np.maximum(bite_um, 1e-3)
        v = np.maximum(surface_m_s, self.speed_floor)
        x = np.minimum(h, 25.0) / 0.25
        y = v / 8.0
        u = self.u_ref * x ** (-self.size_exp) * y**self.speed_exp
        u *= np.minimum(1.0, 25.0 / h)
        ratio = self.normal_ratio * y**self.ratio_speed_exp * x**self.ratio_size_exp
        rub = self.rub_mpa * surface_m_s / (surface_m_s + 0.05)
        return u, ratio, rub


@lru_cache(maxsize=2)
def frozen(name):
    """Explicit branch, no implicit choice of the lowest training error."""
    dataset = json.loads(FORCE_SET.read_text(encoding="ascii"))
    if name not in dataset["retained"]:
        raise ValueError("Force law outside the locked uncertainty set")
    return LocalLaw(**dataset["coefficients"][name])


@dataclass(frozen=True, slots=True)
class Patch:
    area: np.ndarray
    outward: np.ndarray
    tangent: np.ndarray
    lever: np.ndarray
    surface_m_s: np.ndarray
    bite_um: np.ndarray
    rate: np.ndarray
    feed: np.ndarray
    omega: float


@lru_cache(maxsize=12)
def quadrature(order):
    abscissas, weights = np.polynomial.legendre.leggauss(order)
    return (abscissas + 1.0) * 0.5, weights * 0.5


def ball_contact(
    radius,
    depth,
    feed,
    rpm,
    edges,
    *,
    plunge=False,
    tilt_deg=0.0,
    spin=1,
    order=32,
    passing=None,
):
    """Integrate only the advancing part of a spherical cap.

    A lateral stroke advances along +Y over a horizontal surface. At zero
    tilt the rotation axis is +X (Fig. 6, Sensors 2020 20 3325). Axial
    plunge advances along -Z. The weights are true surface areas. `passing`
    gives the edges at a share of the equator radius, if they are not all there.
    """
    if (
        not all(math.isfinite(x) for x in (radius, depth, feed, rpm, tilt_deg))
        or not 0 < depth <= radius
        or rpm <= 0
        or feed < 0
        or spin not in (-1, 1)
        or type(edges) is not int
        or edges < 1
        or not 4 <= order <= 256
    ):
        raise ValueError("Invalid cap")
    nodes, weights = quadrature(order)
    theta_max = math.acos(1 - depth / radius)
    phi_max = math.tau if plunge else math.pi
    theta, phi = np.meshgrid(nodes * theta_max, nodes * phi_max, indexing="ij")
    area = radius**2 * np.sin(theta) * np.outer(weights, weights) * phi_max * theta_max
    outward = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), -np.cos(theta)],
        axis=-1,
    ).reshape(-1, 3)
    a = math.radians(tilt_deg)
    axis = (
        np.array([0.0, 0.0, 1.0])
        if plunge
        else np.array([math.cos(a), 0.0, math.sin(a)])
    )
    motion = np.array([0.0, 0.0, -feed]) if plunge else np.array([0.0, feed, 0.0])
    velocity = np.cross(axis * spin, outward)
    norm = np.linalg.norm(velocity, axis=1)
    tangent = velocity / norm[:, None]
    lever = radius * norm
    omega = math.tau * rpm / 60.0
    approach = outward @ motion
    count = edges if passing is None else passing(edges, norm)
    return Patch(
        area.ravel(),
        outward,
        tangent,
        lever,
        lever * omega * 0.001,
        approach * (60000.0 / (rpm * count)),
        area.ravel() * approach,
        motion,
        omega,
    )


@dataclass(frozen=True, slots=True)
class Result:
    force_n: tuple
    tangential_n: float
    normal_n: float
    torque_nm: float
    rate_mm3_s: float
    cut_w: float
    rub_w: float
    drive_w: float
    feed_w: float

    @property
    def observed_axes(self):
        return np.abs(self.force_n[1:])

    @property
    def specific_j_mm3(self):
        return self.drive_w / self.rate_mm3_s if self.rate_mm3_s else None


def reaction(patch, law):
    """Project local tangential and inward-normal reactions onto sensor axes."""
    u, k, rub = law.fields(patch.bite_um, patch.surface_m_s)
    cut = u * patch.rate
    shear = rub * patch.area
    ft = cut / patch.surface_m_s + shear
    fn = k * ft
    force = -(ft @ patch.tangent + fn @ patch.outward)
    torque = float(ft @ patch.lever) * 0.001
    return Result(
        tuple(map(float, force)),
        float(ft.sum()),
        float(fn.sum()),
        torque,
        float(patch.rate.sum()),
        float(cut.sum()),
        float(shear @ patch.surface_m_s),
        torque * patch.omega,
        float(-force @ patch.feed) * 0.001,
    )
