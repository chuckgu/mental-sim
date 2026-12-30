"""Pressure-driven saline circuit for the synthetic lamina.

Pressures are gauge mmHg relative to the operative field, flow rates mL/min,
time seconds, compliance mL/mmHg. No patient or device recommendation.
"""

from dataclasses import dataclass
import math

from scipy.optimize import brentq

from .saline import MU, RHO, GRAVITY
from .current import BORE

MMHG_PA = 133.322387415


def head_mmhg(height_cm):
    """Column height above the model field. No pump curve."""
    if not 0.0 <= height_cm <= 100.0:
        raise ValueError("Invalid reservoir height")
    return RHO * (GRAVITY * 0.001) * height_cm * 0.01 / MMHG_PA


def _positive(*values):
    if not all(math.isfinite(x) and x > 0.0 for x in values):
        raise ValueError("Expected positive finite physical parameters")


def _fraction(s):
    if not 0.0 <= s <= 1.0:
        raise ValueError("Invalid fraction of open mouth area")


def darcy(re):
    """Churchill 1977, smooth circular pipe. Return Darcy, not Fanning f."""
    _positive(re)
    if re < 100.0:
        # The laminar term is exact at float precision here, including
        # near zero where the other term would overflow.
        return 64.0 / re
    a = (2.457 * 0.9 * math.log(re / 7.0)) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + (a + b) ** -1.5) ** (1.0 / 12.0)


@dataclass(frozen=True, slots=True)
class Tube:
    diameter_mm: float = 2 * BORE
    length_mm: float = 150.0

    def __post_init__(self):
        _positive(self.diameter_mm, self.length_mm)

    @property
    def area_mm2(self):
        return math.pi * (self.diameter_mm * 0.5) ** 2

    def drop(self, rate, open_fraction=1.0):
        """Loss from the chamber to the vacuum reservoir."""
        _fraction(open_fraction)
        if not math.isfinite(rate) or rate < 0.0 or (not open_fraction and rate):
            raise ValueError("Impossible tube flow")
        if rate == 0.0:
            return 0.0
        v = rate / (self.area_mm2 * 60.0)
        re = RHO * v * (self.diameter_mm * 0.001) / MU
        bore = 1.0 + darcy(re) * self.length_mm / self.diameter_mm
        return RHO / (2.0 * MMHG_PA) * (bore * v * v + 0.5 * (v / open_fraction) ** 2)

    def free_limit(self, dp, open_fraction):
        """Upper bound ignoring distributed friction, in mL/min."""
        s = open_fraction
        return (
            60.0
            * self.area_mm2
            * s
            * math.sqrt(2.0 * MMHG_PA * dp / (RHO * (s * s + 0.5)))
        )

    def flow(self, dp, open_fraction=1.0):
        _fraction(open_fraction)
        if dp < 0.0 or not math.isfinite(dp):
            raise ValueError("Invalid driving pressure")
        if not open_fraction or not dp:
            return 0.0
        return brentq(
            lambda q: self.drop(q, open_fraction) - dp,
            0.0,
            self.free_limit(dp, open_fraction),
            xtol=1.0e-12,
        )

    def load_mn(self, dp, rate, s):
        """Estimated pressure force on the covered area. No tissue response."""
        if s == 1.0:
            return 0.0
        # The entrance drop is carried by the obstruction. A sealed mouth
        # has no line loss, so the full pressure difference acts on it.
        local = (
            dp
            if not s
            else 0.25 * RHO / MMHG_PA * (rate / (60.0 * self.area_mm2 * s)) ** 2
        )
        return local * MMHG_PA * self.area_mm2 * (1.0 - s) * 0.001


@dataclass(frozen=True, slots=True)
class Supply:
    height_cm: float = 50.0
    vacuum_mmhg: float | None = None
    outlet_open: bool = True

    def __post_init__(self):
        head_mmhg(self.height_cm)
        pv = self.vacuum_mmhg
        if (
            type(self.outlet_open) is not bool
            or pv is not None
            and (not math.isfinite(pv) or pv > 0)
        ):
            raise ValueError("Invalid valve or vacuum setting")


@dataclass(frozen=True, slots=True)
class Bleeding:
    pressure_mmhg: float = 0.0
    wall_conductance: float = 0.0
    vein_conductance: float = 0.0

    def __post_init__(self):
        if not all(
            math.isfinite(x) and x >= 0
            for x in (self.pressure_mmhg, self.wall_conductance, self.vein_conductance)
        ):
            raise ValueError("Invalid exposed source")

    def flows(self, pressure):
        head = max(0.0, self.pressure_mmhg - pressure)
        return head * self.wall_conductance, head * self.vein_conductance


@dataclass(frozen=True, slots=True)
class Flow:
    dt_s: float
    pressure_mmhg: float
    inlet: float
    outlet: float
    suction: float
    wall: float
    vein: float
    storage: float
    open_fraction: float
    seal_mn: float
    air: bool

    @property
    def blood(self):
        return self.wall + self.vein

    @property
    def residual(self):
        return self.inlet + self.blood - self.outlet - self.suction - self.storage

    @property
    def error_ml(self):
        return abs(self.residual) * self.dt_s / 60.0


@dataclass(frozen=True, slots=True)
class Circuit:
    r_in: float = 0.0755
    r_out: float = 0.1422
    compliance: float = 0.10
    tube: Tube = Tube()

    def __post_init__(self):
        _positive(self.r_in, self.r_out, self.compliance)

    def steady(self, feed, source=Bleeding(), *, open_fraction=1.0):
        return self._solve(0.0, 0.0, feed, source, open_fraction)

    def step(self, pressure, dt_s, feed, source=Bleeding(), *, open_fraction=1.0):
        _positive(dt_s)
        if pressure < 0 or not math.isfinite(pressure):
            raise ValueError("Cannot continue an air-ingress episode")
        return self._solve(pressure, dt_s, feed, source, open_fraction)

    def _solve(self, initial, dt, feed, source, s):
        """Backward Euler. Eliminate the piecewise linear chamber equation.

        Only the tube rate needs a scalar solve. Net influx is monotone in
        the opposite direction from pressure loss. Stop at zero pressure
        on a downward crossing, including a crossing within the step.
        """
        _fraction(s)
        ps = head_mmhg(feed.height_cm)
        pv = feed.vacuum_mmhg
        cap = 60.0 * self.compliance / dt if dt else 0.0
        gi = 1.0 / self.r_in
        go = 1.0 / self.r_out if feed.outlet_open else 0.0
        gb = source.wall_conductance + source.vein_conductance
        drive = initial * cap + ps * gi
        g = cap + gi + go

        def pressure(q):
            a = (drive - q) / g
            if a >= source.pressure_mmhg:
                return a
            return (drive - q + source.pressure_mmhg * gb) / (g + gb)

        q = 0.0
        air = False
        if pv is not None and s:

            def balance(rate):
                return self.tube.drop(rate, s) + pv - pressure(rate)

            at_zero = drive + source.pressure_mmhg * gb
            upper = min(at_zero, self.tube.free_limit(pressure(0.0) - pv, s))
            if upper == at_zero and self.tube.drop(at_zero, s) + pv < 0.0:
                if not dt:
                    raise ValueError("No liquid-only steady state")
                q = self.tube.flow(-pv, s)
                # At P=0, the exact discrete through-volume accepted before
                # admitting air is determined by the chamber compliance.
                dt = (
                    60.0
                    * self.compliance
                    * initial
                    / (q - ps * gi - source.pressure_mmhg * gb)
                )
                air = True
            elif upper > 0.0:
                q = brentq(balance, 0.0, upper, xtol=1.0e-12)
        p = 0.0 if air else max(0.0, pressure(q))
        a, b = source.flows(p)
        seal = 0.0 if pv is None else self.tube.load_mn(p - pv, q, s)
        inlet = (ps - p) * gi
        outlet = p * go
        storage = 60.0 * self.compliance * (p - initial) / dt if dt else 0.0
        return Flow(dt, p, inlet, outlet, q, a, b, storage, s, seal, air)
