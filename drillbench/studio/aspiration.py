"""Pressure and normal tissue contact on a local uncut synthetic fixture.

This isolates one mouth and the saline circuit. It does not solve a second
flow field or modify the scoring of an existing study.
"""

from dataclasses import dataclass
import math

from .cannula import SPEED
from .hydraulics import Circuit, Flow, Supply
from .mouth_patch import above
from .spring_mode import calibrated

ENGINE = "atlas-l4-aspiration/1"
TASK = "l4-aspiration/1"


@dataclass(frozen=True, slots=True)
class Command:
    """Normal target above the undeformed rim contact plane, valve, gauge pressure."""

    offset_mm: float
    vacuum_mmhg: float | None

    def __post_init__(self):
        if not 0.0 <= self.offset_mm <= 1.0 or (
            self.vacuum_mmhg is not None and not -120.0 <= self.vacuum_mmhg <= 0.0
        ):
            raise ValueError("Outside the synthetic approach or pressure range")


@dataclass(frozen=True, slots=True)
class Reading:
    time_s: float
    offset_mm: float
    displacement_mm: float
    gap_mm: float
    normal_mn: float
    balance_n: float
    contact: bool
    flow: Flow


class Chamber:
    """One-dimensional approach over a registered target. No cut or blood source."""

    def __init__(
        self,
        name,
        *,
        initial_mm=0.5,
        height_cm=50.0,
        circuit=Circuit(),
        sectors=64,
        rings=12,
        lip=5,
        damping_ratio=None,
    ):
        command = Command(initial_mm, None)
        c = calibrated(name)
        self.spring = c.start()
        if damping_ratio is not None:
            if not math.isfinite(damping_ratio) or damping_ratio < 0:
                raise ValueError("Invalid damping sensitivity")
            self.spring.damping *= damping_ratio / c.damping_ratio
        aperture = above(c.mode.tissue, sectors=sectors, rings=rings, lip=lip)
        self.lip = aperture.follow(-c.mode.phi[:, 2])
        self._initialize(command, circuit, height_cm, aperture.area_mm2)

    def _initialize(self, command, circuit, height_cm, area_mm2):
        if abs(circuit.tube.area_mm2 - area_mm2) > 1.0e-10:
            raise ValueError("The physical and hydraulic bores must coincide")
        self.offset_mm = command.offset_mm
        self.circuit = circuit
        self.height_cm = height_cm
        self.pressure = self.circuit.steady(Supply(height_cm)).pressure_mmhg
        self.time_s = self.contact_s = 0.0
        self.events = 0
        self.contact = False
        self.air = False

    def _loading(self):
        return self.lip.state(self.offset_mm, self.spring.x)

    def opening(self):
        return self._loading()[0]

    def _advance(self, flow, leverage, end, dt):
        stop, arm = self.lip.limit(end)
        applied = -flow.seal_mn * 0.001 * leverage
        if dt > 0.0:
            self.spring.step(dt, lambda _: applied, minimum=stop)
        normal = 1000 * self.spring.boundary_n / arm
        gap = self.lip.gap(end, self.spring.x)
        return gap, normal

    def step(self, command, dt_s=0.00025):
        if self.air or not 0.0 < dt_s <= 0.001:
            raise ValueError("Stopped episode or invalid flow step")
        s, leverage = self._loading()
        # The opening is sampled at the start of the interval. The chamber
        # pressure and tube flow are solved together, then drive the springs.
        flow = self.circuit.step(
            self.pressure,
            dt_s,
            Supply(self.height_cm, command.vacuum_mmhg),
            open_fraction=s,
        )
        dt = flow.dt_s
        travel = SPEED * dt
        end = self.offset_mm + max(
            -travel, min(travel, command.offset_mm - self.offset_mm)
        )
        gap, normal = self._advance(flow, leverage, end, dt)
        if gap < -1.0e-10 or abs(gap * normal) > 1.0e-8:
            raise RuntimeError("Lip contact complementarity failed")
        touching = normal > 1.0e-8
        self.events += int(touching and not self.contact)
        self.contact = touching
        self.contact_s += dt * touching
        self.pressure = flow.pressure_mmhg
        self.time_s += dt
        self.offset_mm = end
        self.air = flow.air
        return Reading(
            self.time_s,
            end,
            -self.spring.x,
            gap,
            normal,
            self.spring.residual_n,
            touching,
            flow,
        )
