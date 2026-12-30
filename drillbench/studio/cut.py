"""M1 cutting contact -> transport. RSP millimetres, SI work and external wrench.

Each parcel represents a volume of grains. Its diameter sets a hydrodynamic
length, not the volume of all the grains it stands for. Volumes are the single
source of truth. The receiving solver must redistribute, never duplicate them.
"""

from dataclasses import dataclass, field
from enum import IntEnum
import math

import numpy as np

ENGINE = "atlas-l4-m1/1"
TASK = "l4-milling/1"
# Flutes counted by position, struts cut one by one. See MILLING-2.md.
SECOND = ("atlas-l4-m1/2", "l4-milling/2")
INTERFACE = "drillbench.cut/1"
PHASE_INTERFACE = "drillbench.cut/2"
GRAIN_KG_M3 = 2000.0  # Materials 15 (2022) 6414, table 1. Assumed for all dry grains.


class Layer(IntEnum):
    TRABECULAR = 0
    TRANSITION = 1
    CORTEX = 2


class Mechanism(IntEnum):
    ABRASION = 0
    CHIP = 1
    MIXED = 2
    CRACK = 3
    PLATE = 4
    STRUT = 5
    OVERLOAD = 6


PARCEL = np.dtype(
    [
        ("position_mm", "<f8", (3,)),
        ("velocity_mm_s", "<f8", (3,)),
        ("diameter_mm", "<f8"),
        ("volume_mm3", "<f8"),
        ("layer", "u1"),
        ("mode", "u1"),
    ]
)
EMPTY = np.empty(0, dtype=PARCEL)
EMPTY.flags.writeable = False
ZERO = (0.0, 0.0, 0.0)


def kinetic_j(parcels):
    if not len(parcels):
        return 0.0
    velocity = parcels["velocity_mm_s"]
    return float(
        0.5
        * GRAIN_KG_M3
        * 1e-15
        * (parcels["volume_mm3"] @ np.einsum("ij,ij->i", velocity, velocity))
    )


@dataclass(frozen=True, slots=True)
class CutStep:
    """One completed interval. Forces and moments act on the tool at the TCP.

    torque_nm is the nonnegative spindle effort opposing the axial reaction
    moment. The work budget concerns the cut, with a fixed tool inclination per
    interval. It excludes robot motors, free spindle losses and other tissues.
    """

    time_s: float
    dt_s: float
    parcels: np.ndarray
    axis: tuple = (0.0, 0.0, 1.0)
    velocity_mm_s: tuple = ZERO
    force_n: tuple = ZERO
    moment_nm: tuple = ZERO
    rpm: float = 0.0
    chip_um: float = 0.0
    normal_n: float = 0.0
    tangential_n: float = 0.0
    torque_nm: float = 0.0
    removed_mm3: float = 0.0
    fracture_j: float = 0.0
    heat_j: float = 0.0
    elastic_delta_j: float = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.parcels, np.ndarray)
            or self.parcels.dtype != PARCEL
            or self.parcels.ndim != 1
        ):
            raise ValueError("Invalid debris array")
        if len(self.parcels):
            frozen = self.parcels.copy()
            frozen.flags.writeable = False
            object.__setattr__(self, "parcels", frozen)

    @property
    def feed_j(self):
        return -math.sumprod(self.force_n, self.velocity_mm_s) * self.dt_s * 1e-3

    @property
    def drive_j(self):
        return math.tau * self.torque_nm * self.rpm * self.dt_s / 60

    @property
    def kinetic_j(self):
        return kinetic_j(self.parcels)

    @property
    def rate_mm3_s(self):
        return self.removed_mm3 / self.dt_s

    @property
    def emitted_mm3(self):
        return float(self.parcels["volume_mm3"].sum())

    @property
    def accounted_mm3(self):
        return self.emitted_mm3

    @property
    def residual_j(self):
        return (
            self.drive_j
            + self.feed_j
            - self.elastic_delta_j
            - self.fracture_j
            - self.heat_j
            - self.kinetic_j
        )

    def validate(self):
        for v in (self.axis, self.force_n, self.velocity_mm_s, self.moment_nm):
            if len(v) != 3 or not all(map(math.isfinite, v)):
                raise ValueError("Invalid cutting vector")
        fields = (
            self.rpm,
            self.chip_um,
            self.normal_n,
            self.tangential_n,
            self.torque_nm,
            self.removed_mm3,
            self.fracture_j,
            self.heat_j,
        )
        if (
            not all(
                map(
                    math.isfinite,
                    (*fields, self.time_s, self.dt_s, self.elastic_delta_j),
                )
            )
            or min(fields) < 0
            or self.time_s < self.dt_s
            or self.dt_s <= 0
            or self.rpm == 0
            and self.removed_mm3 > 0
        ):
            raise ValueError("Invalid cutting state")
        if (
            abs(math.hypot(*self.axis) - 1) > 1e-9
            or abs(self.torque_nm + math.sumprod(self.axis, self.moment_nm)) > 1e-10
        ):
            raise ValueError("Inconsistent spindle wrench")
        p = self.parcels
        if len(p) and (
            not all(np.isfinite(p[key]).all() for key in PARCEL.names[:4])
            or np.any(p["volume_mm3"] <= 0)
            or np.any(p["diameter_mm"] <= 0)
            or np.any(p["layer"] > max(Layer))
            or np.any(p["mode"] > max(Mechanism))
        ):
            raise ValueError("Invalid debris parcel")
        if not math.isclose(
            self.accounted_mm3, self.removed_mm3, rel_tol=1e-11, abs_tol=1e-14
        ):
            raise ValueError("Removal and debris volumes differ")
        if not math.isfinite(self.residual_j) or abs(self.residual_j) > 1e-10:
            raise ValueError("Cutting work does not balance")


def empty_step(time_s, dt_s):
    return CutStep(time_s, dt_s, EMPTY)


# Version two distinguishes the mineralised matrix and the displaced pore
# contents. Only the former has a particle radius and a ballistic velocity.
MARROW = np.dtype(
    [("position_mm", "<f8", (3,)), ("volume_mm3", "<f8"), ("layer", "u1")]
)
NO_MARROW = np.empty(0, dtype=MARROW)
NO_MARROW.flags.writeable = False


@dataclass(frozen=True, slots=True)
class PhaseStep(CutStep):
    """drillbench.cut/2. Marrow is entrained locally in the fluid."""

    marrow: np.ndarray = field(default_factory=lambda: NO_MARROW)

    def __post_init__(self):
        CutStep.__post_init__(self)
        m = self.marrow
        if not isinstance(m, np.ndarray) or m.dtype != MARROW or m.ndim != 1:
            raise ValueError("Invalid marrow array")
        if len(m):
            frozen = m.copy()
            frozen.flags.writeable = False
            object.__setattr__(self, "marrow", frozen)

    @property
    def mineral_mm3(self):
        return self.emitted_mm3

    @property
    def marrow_mm3(self):
        return float(self.marrow["volume_mm3"].sum())

    @property
    def accounted_mm3(self):
        return self.mineral_mm3 + self.marrow_mm3

    @property
    def specific_j_mm3(self):
        if not self.removed_mm3:
            return None
        return (self.drive_j + self.feed_j - self.elastic_delta_j) / self.removed_mm3

    def validate(self):
        m = self.marrow
        if len(m) and (
            not np.isfinite(m["position_mm"]).all()
            or not np.isfinite(m["volume_mm3"]).all()
            or np.any(m["volume_mm3"] <= 0)
            or np.any(m["layer"] > max(Layer))
        ):
            raise ValueError("Invalid marrow release")
        CutStep.validate(self)
