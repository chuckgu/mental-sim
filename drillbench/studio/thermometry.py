"""Dimensional thermal inputs. These surrogates are not clinical endpoints."""

from dataclasses import dataclass
from enum import IntEnum
import math
from types import MappingProxyType
import numpy as np

R_GAS = 8.31446261815324  # J/(mol K)
KELVIN = 273.15
MAX_C = 100.0
A = 5.6e63  # s^-1, Agah et al., human arterial tissue, 66–76 °C
ACTIVATION = 430000.0  # J/mol
NEURAL_K = 27900.0  # assumed interpolation from porcine nerve-root data
NEURAL_SECONDS = 277.5


class Tissue(IntEnum):
    VOID = 0
    WATER = 1
    BLOOD = 2
    VESSEL = 3
    LIGAMENT = 4
    NERVE = 5
    DURA = 6
    FAT = 7
    CORTICAL = 8
    CANCELLOUS = 9


@dataclass(frozen=True, slots=True)
class Property:
    conductivity: float  # W/(m K)
    heat_capacity: float  # J/(kg K)
    density: float  # kg/m³

    @property
    def capacity_j_mm3_k(self):
        return self.density * self.heat_capacity * 1e-9

    @property
    def diffusivity_mm2_s(self):
        return self.conductivity * 1e-3 / self.capacity_j_mm3_k


# Rounded inputs from IT'IS v4.1, doi:10.13099/VIP21000-04-1.
# Water approximates the thermal properties of the saline carrier only.
PROPERTIES = MappingProxyType(
    {
        Tissue.WATER: Property(0.60, 4178, 994),
        Tissue.BLOOD: Property(0.52, 3617, 1050),
        Tissue.VESSEL: Property(0.46, 3306, 1102),
        Tissue.LIGAMENT: Property(0.47, 3432, 1142),
        Tissue.NERVE: Property(0.49, 3613, 1075),
        Tissue.DURA: Property(0.44, 3364, 1174),
        Tissue.FAT: Property(0.21, 2348, 911),
        Tissue.CORTICAL: Property(0.32, 1313, 1908),
        Tissue.CANCELLOUS: Property(0.31, 2274, 1178),
    }
)


def _kelvin(temperature_c):
    x = np.asarray(temperature_c, dtype=np.float64)
    if not np.all((x >= 0.0) & (x <= MAX_C)):
        raise ValueError("Expected a liquid-phase temperature in Celsius")
    return x + KELVIN


def kinetic(temperature_c):
    """Vessel damage rate, 1/s. Extrapolation outside the arterial experiment."""
    return A * np.exp(-ACTIVATION / (R_GAS * _kelvin(temperature_c)))


def neural(temperature_c):
    """Accumulated exposure proxy per second from an assumed t50 law."""
    return (
        np.exp(-NEURAL_K * (1.0 / _kelvin(temperature_c) - 1.0 / (50.0 + KELVIN)))
        / NEURAL_SECONDS
    )


def convection(speed_mm_s, pitch_mm, tip_diameter_mm):
    """Water half-cell conductance floor and assumed laminar plate model, W/(m² K)."""
    if not (
        math.isfinite(pitch_mm)
        and math.isfinite(tip_diameter_mm)
        and pitch_mm > 0
        and tip_diameter_mm > 0
    ):
        raise ValueError("Invalid local wall dimensions")
    speed = np.abs(np.asarray(speed_mm_s, dtype=float))
    if not np.isfinite(speed).all():
        raise ValueError("Invalid tangential velocity")
    water = PROPERTIES[Tissue.WATER]
    length = 1e-3 * tip_diameter_mm
    re = 1005.0 * speed * 1e-3 * length / 0.001
    pr = 0.001 * water.heat_capacity / water.conductivity
    nu = 0.664 * np.sqrt(re) * pr ** (1.0 / 3.0)
    return water.conductivity * np.maximum(2.0e3 / pitch_mm, nu / length)


@dataclass(frozen=True, slots=True)
class Electrode:
    """Assumed circular equivalent area, depth attenuation and tissue power fraction."""

    radius_mm: float = 1.5
    penetration_mm: float = 0.6
    share: float = 0.35

    def __post_init__(self):
        if not (
            0 <= self.share <= 1
            and all(
                math.isfinite(x) and x > 0
                for x in (self.radius_mm, self.penetration_mm)
            )
        ):
            raise ValueError("Invalid energy partition or dimensions")

    def split(self, power_w):
        if not math.isfinite(power_w) or power_w < 0:
            raise ValueError("Invalid applied power")
        tissue = self.share * power_w
        return tissue, power_w - tissue
