"""Implicit tissue motion and contact while the tube and fluid pressure move."""

import math

import numpy as np

from .aspiration import Command, Chamber
from .hydraulics import Circuit
from .surface_modes import TissueSurface, Projection

TASK = "l4-aspiration/2"
ENGINE = "atlas-l4-aspiration/2"


class Motion:
    """Backward Euler in retained normal coordinates with one spring history."""

    def __init__(self, name, *, quadrature=1):
        self.surface = s = TissueSurface(name, quadrature=quadrature)
        self.y = np.zeros_like(s.axis)
        self.v = np.zeros_like(s.axis)
        self._dt = None
        self.normal_mn = self.peak_mm = self.max_complement = 0.0

    def step(self, upward_n, offset_mm, dt):
        if not 0.0 < dt <= 0.001 or upward_n.shape != self.y.shape:
            raise ValueError("Unexpected integration interval or load")
        s = self.surface
        if dt != self._dt:
            self._tangent = s.tangent + s.mass / dt**2 + s.damping / dt
            self._projection = Projection(self._tangent, s.rim)
            self._dt = dt
        force = upward_n + (s.mass @ (self.v + self.y / dt) + s.damping @ self.y) / dt
        keep = math.exp(-dt / 0.115)
        result = s._solve(force, offset_mm, self._projection, self._tangent, keep)
        self.v = (result.y - self.y) / dt
        self.y = result.y
        h = s.spring
        h.x = float(s.dual @ self.y)
        h.velocity = float(s.dual @ self.v)
        h.memory += (1.0 - keep) * (h.mode.extension(h.x) - h.memory)
        h.residual_n = result.residual_n
        self.normal_mn = result.normal_mn
        self.peak_mm = max(self.peak_mm, float(np.abs(self.y).max()))
        self.max_complement = max(self.max_complement, result.complement_n_mm)
        return result


class SurfaceChamber(Chamber):
    """The same circuit and actuator as /1, with a deformable footprint."""

    def __init__(
        self, name, *, initial_mm=0.5, height_cm=50.0, circuit=Circuit(), quadrature=1
    ):
        command = Command(initial_mm, None)
        self.motion = Motion(name, quadrature=quadrature)
        s = self.motion.surface
        self.spring = s.spring
        self._initialize(command, circuit, height_cm, s.mouth.area_mm2)

    def _loading(self):
        return self.motion.surface.loading(self.motion.y, self.offset_mm)

    def _advance(self, flow, weights, end, dt):
        m = self.motion
        if dt == 0.0:
            return m.surface.gap(m.y, end), m.normal_mn
        result = m.step(flow.seal_mn * 0.001 * weights, end, dt)
        return result.gap_mm, result.normal_mn
