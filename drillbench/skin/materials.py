"""Coefficients for research surrogates. See SKIN_LIGHT.md for provenance.

A label in the optical mesh can carry a recipe by name, a measured
constant, or a callable mapping wavelength in nm to Optical. Neither the
transport nor the heat solver assumes a particular list of tissues.
"""

from dataclasses import dataclass
from math import exp, isfinite, log

import numpy as np

from ..studio.thermometry import A, ACTIVATION, PROPERTIES, R_GAS, Tissue
from .photons import Optical


@dataclass(frozen=True)
class Kinetics:
    frequency_s: float
    activation_j_mol: float

    def __post_init__(self):
        if not (
            0 < self.frequency_s < float("inf")
            and 0 < self.activation_j_mol < float("inf")
        ):
            raise ValueError("Expected positive Arrhenius coefficients")

    @property
    def logarithmic(self):
        return log(self.frequency_s), self.activation_j_mol / R_GAS

    @property
    def parameters(self):
        return (*self.logarithmic, 0.0, 0.0), 0.0

    def rate(self, temperature_c):
        a, e = self.logarithmic
        return np.exp(np.minimum(65.0, a - e / (np.asarray(temperature_c) + 273.15)))


@dataclass(frozen=True)
class HeatShock:
    """Two limiting rates for a constant T, integrated locally in time.

    Lukač et al., doi:10.1007/s10103-018-02704-1, eq. 4. Varying profiles
    are a different approximation from the authors' exposure-level method.
    """

    long: Kinetics
    short: Kinetics
    power: float

    def __post_init__(self):
        if not 0 < self.power < float("inf"):
            raise ValueError("Expected a positive transition power")

    @property
    def parameters(self):
        return (*self.long.logarithmic, *self.short.logarithmic), self.power

    def rate(self, temperature_c):
        (a, e, b, f), p = self.parameters
        kelvin = np.asarray(temperature_c) + 273.15
        k = -np.logaddexp(-p * (a - e / kelvin), -p * (b - f / kelvin)) / p
        return np.exp(np.minimum(k, 65.0))


BULK = Kinetics(1.8e51, 327000.0)  # Weaver–Stoll baseline in the first version.
# The exponent on E1 in the printed text is inconsistent with Fig. 5.
# See SKIN_VALIDATION.md for both calculations and the pulse-shape check.
SKIN = HeatShock(Kinetics(4.7e89, 567000.0), Kinetics(1.45e4, 10300.0), 0.161)
WALL = Kinetics(A, ACTIVATION)  # Agah, excised arteries, extrapolated here


@dataclass(frozen=True)
class Thermal:
    """Conductivity (W/m/K), specific heat per volume (J/m³/K) and available water (kg/m³)."""

    k: float
    capacity: float
    kinetics: Kinetics | HeatShock | None = None
    water_kg_m3: float = 0.0

    def __post_init__(self):
        if not (
            isfinite(self.k)
            and isfinite(self.capacity)
            and self.k > 0
            and self.capacity > 0
            and 0 <= self.water_kg_m3 < float("inf")
        ):
            raise ValueError("Expected a positive conductivity and heat capacity")

    @property
    def alpha_mm2_s(self):
        return 1e6 * self.k / self.capacity

    @classmethod
    def from_tissue(cls, name, kinetics=None, *, water_kg_m3=0.0):
        p = PROPERTIES[Tissue[name]]
        return cls(p.conductivity, p.density * p.heat_capacity, kinetics, water_kg_m3)


# Tunnell 2003, 1369 for the first three. Blood kinetics are a proxy used
# only for the optical state. The vascular wall has its own temperature.
# Water concentrations are independent inputs to the enthalpy balance.
# The blood fraction is a measurement, the other values are assumptions.
# See SKIN_PHASE.md for the mass budget, assumptions and sources.
THERMAL = {
    "epidermis": Thermal(0.26, 1200 * 3600, SKIN, 650.0),
    "dermis": Thermal(0.53, 1200 * 3600, SKIN, 700.0),
    "blood": Thermal(0.53, 1200 * 3600, WALL, 0.797 * PROPERTIES[Tissue.BLOOD].density),
    "wall": Thermal.from_tissue("VESSEL", WALL, water_kg_m3=700.0),
    "fat": Thermal.from_tissue("FAT", water_kg_m3=100.0),
}


# Tunnell at 585. Other bands use a reference oxy/deoxy blend (75/25)
# of the compilation by Bosschaart et al., linearly interpolated and rounded.
# Last coefficient: metHb extinction (Randeberg via Waterloo), converted
# to inverse cm at 150 g/L. No extrapolation of that spectrum into the IR.
def _met(extinction):
    return log(10.0) * 150 / 64500 * extinction


# nm: whole blood, metHb, fat absorption, fat reduced scattering (all cm^-1).
# The fat values are interpolated from Shimojo et al. Table 3.
BANDS = {
    460: (199.8, _met(34103), 4.2, 22.7),
    500: (106.6, _met(36359), 2.68, 20.64),
    532: (215.3, _met(27079), 1.5, 18.9),
    550: (243.9, _met(20651), 1.33, 18.56),
    585: (191.0, _met(15166), 0.995, 17.89),
    595: (66.2, _met(13342), 0.9, 17.7),
    600: (38.5, _met(12878), 0.873, 17.63),
    630: (7.78, _met(15355), 0.711, 17.23),
    650: (5.7, _met(7825), 0.671, 16.85),
    694: (3.76, _met(910), 0.6, 16.0),
    755: (4.075, None, 0.4, 14.3),
    1064: (3.9, None, 0.3, 11.1),
}


# Difference in blood absorption per unit oxygen saturation (cm^-1).
# Bosschaart et al. 2014, table 1, oxy minus deoxy, interpolated linearly.
# Use the slope about the original 75% reference, preserving its rounding
# and in particular the separately measured 191 /cm at 585 nm.
OXY_DELTA = {
    460: 113.7,
    500: 15.5,
    532: 38.2,
    550: -21.3,
    585: 14.85,
    595: -61.9,
    600: -49.1,
    630: -19.9,
    650: -16.4,
    694: -9.84,
    755: -5.9,
    1064: 2.5,
}


def pigment_cm(nm, exponent=4.0):
    return (6.6e11 * 585**-3.33) * (nm / 585) ** -exponent


def properties(
    name,
    nm,
    pigment=0.0,
    altered=False,
    *,
    dermal_blood=0.0131,
    saturation=0.75,
    melanin_exponent=4.0,
):
    """Constitutive hypotheses, not a spectrophotometric calibration.

    For heat-altered material use measured optical changes at selected
    bands. Transferring the ratios between tissues and bands is an
    assumption. There is no conversion based on a visual target.
    """
    if not (
        0 <= pigment <= 1
        and 0 <= dermal_blood <= 1
        and 0 <= saturation <= 1
        and 0 < melanin_exponent < float("inf")
        and nm in BANDS
    ):
        raise ValueError("Use a tabulated wavelength and a volume fraction")
    blood, met, fat, fat_s = BANDS[nm]
    blood += (saturation - 0.75) * OXY_DELTA[nm]
    if name == "blood":
        # Scale the 585-nm scattering by the approximate whole-blood
        # wavelength dependence (Roggan et al. 1999). Keep g fixed.
        scatter = 467 * (nm / 585.0) ** -1.7
        if altered:
            # MetHb production and thermal scattering are separate effects.
            blood = 0.25 * blood + 0.75 * met if met is not None else blood
            scatter *= 1.393
        return Optical(blood, scatter, 0.99)
    if name == "fat":
        return Optical(fat, fat_s / 0.1, 0.9)
    base = 0.244 + 85.3 * exp(-(nm - 154) / 66.2)
    # Salomatina et al. in Jacques 2013, table 1, rows 7 and 6.
    # The fitted quantity is reduced scattering, not the collision rate.
    g = 0.79
    if name == "epidermis":
        absorption = (1 - pigment) * base + pigment * pigment_cm(nm, melanin_exponent)
        scattering = 68.7 * (nm / 500) ** -1.161 / (1 - g)
    elif name in ("dermis", "wall"):
        absorption = (
            (1 - dermal_blood) * base + dermal_blood * blood
            if name == "dermis"
            else base
        )
        scattering = 45.3 * (nm / 500) ** -1.292 / (1 - g)
    else:
        raise KeyError(f"Provide optical coefficients for {name!r}")
    if altered:
        # Excised pig dermis at 60 C, 542–576 nm. The separate human
        # epidermis and small-vessel wall changes are unknown.
        absorption *= 1.267
        scattering *= 1.409
    return Optical(absorption, scattering, g)
