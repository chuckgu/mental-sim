"""Normal response of one calibrated, uncut fixture, using its legacy springs.

This reduced coordinate is for central loading only. It is not used to move
a CT, score old runs, or infer any patient-specific property.
"""

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
from scipy.optimize import brentq

from ..atlas import BASE
from ..layers.physics import kernel
from .tissue_fixture import specimen


class Legacy:
    """Direct force and displacement baseline for the isolated structure."""

    def __init__(self, tissue):
        self.p = tissue
        n, m = len(tissue.rest), len(tissue.edges)
        self.q = tissue.rest.copy()
        self.memory = np.zeros(m)
        self._fields = (
            tissue.rest,
            self.q,
            tissue.props,
            tissue.edges,
            tissue.spring,
            np.ones(m, np.uint8),
            self.memory,
            np.zeros(n),
            np.zeros(n),
        )
        if not all(a.flags.c_contiguous for a in self._fields):
            raise ValueError("Expected contiguous mechanical fields")
        self.stepper = kernel(studio=True)
        self._pointers = [a.ctypes.data for a in self._fields]
        self.result = np.empty(9)

    def step(self, tip_mm, dt_s, radius_mm):
        tip = np.ascontiguousarray(tip_mm, dtype=float)
        if (
            tip.shape != (3,)
            or not np.isfinite(tip).all()
            or not 0 < dt_s <= 0.005
            or not 0 < radius_mm <= 5
        ):
            raise ValueError("Invalid reference motion")
        self.result.fill(0.0)
        status = self.stepper(
            len(self.q),
            len(self.memory),
            dt_s,
            radius_mm,
            0.0,
            0.0,
            *self._pointers,
            tip.ctypes.data,
            self.result.ctypes.data,
            0.0,
        )
        if status:
            raise RuntimeError("Legacy response left the local fixture")
        return float(self.result[2])


def raw_step(tissue, q, memory, tip, dt_s, radius_mm):
    """Compare the generalized spring work against an actual C++ step."""
    state = Legacy(tissue)
    state.q[:] = q
    state.memory[:] = memory
    z = state.step(tip, dt_s, radius_mm)
    q[:] = state.q
    memory[:] = state.memory
    return z


class Mode:
    """One dimensionless displacement vector for a central shape change.

    q = rest + x * phi, positive x points downward. Tensions, rest lengths,
    strain stiffening, attachments and relaxation are those of layers/step.cpp.
    """

    def __init__(self, tissue, phi):
        self.tissue = tissue
        phi = np.asarray(phi, dtype=float).copy()
        if (
            phi.shape != tissue.rest.shape
            or not np.isfinite(phi).all()
            or np.any(phi[tissue.fixed])
            or np.min(phi[:, 2]) >= 0
        ):
            raise ValueError("Invalid or unsupported deformation mode")
        self.phi = phi
        a, b = tissue.edges.T
        delta = tissue.rest[b] - tissue.rest[a]
        direction = phi[b] - phi[a]
        self.base = np.sum(delta * delta, axis=1) + 1.0e-16
        self.cross = np.sum(delta * direction, axis=1)
        self.squared = np.sum(direction * direction, axis=1)
        self.anchor = float(tissue.props[:, 0] @ np.sum(phi**2, axis=1))
        self.rest, self.k, self.h = tissue.spring.T.copy()
        # The reference nodes are held by initial reactions to seam preload.
        self.bias = 0.0
        self.bias = self.generalized(0.0)

    def extension(self, x):
        return np.sqrt(self.base + x * (2 * self.cross + x * self.squared)) - self.rest

    def generalized(self, x, memory=None):
        length = np.sqrt(self.base + x * (2 * self.cross + x * self.squared))
        extension = length - self.rest
        e2 = (extension / self.rest) ** 2
        stress = (1.0 + self.h * e2 / (0.30 + e2)) * extension
        if memory is not None:
            stress += 0.75 * (extension - memory)
        slope = (self.cross + x * self.squared) / length
        return float((self.k * stress) @ slope + self.anchor * x - self.bias)

    def points(self, x):
        return self.tissue.rest + x * self.phi

    def centre_index(self, radius_mm):
        z = self.tissue.touch_z(radius_mm)
        return int(np.argmin(np.linalg.norm(self.tissue.rest - [0.0, 0.0, z], axis=1)))


class Sphere:
    """Frictionless contact with the same finite penalty as the VBD reference."""

    def __init__(self, mode, radius_mm, stiffness_n_m):
        if not math.isfinite(stiffness_n_m) or stiffness_n_m <= 0:
            raise ValueError("Expected finite positive contact stiffness")
        self.mode = mode
        self.z0 = mode.tissue.touch_z(radius_mm)
        self.k = stiffness_n_m * 0.001
        self.radius = radius_mm + mode.tissue.props[:, 1]

    def force(self, x, depth_mm):
        toward = self.mode.points(x) - [0.0, 0.0, self.z0 - depth_mm]
        dist2 = np.einsum("ij,ij->i", toward, toward)
        hit = dist2 < self.radius**2
        if not hit.any():
            return 0.0, 0.0
        r = np.sqrt(dist2[hit])
        if np.any(r <= 0):
            raise ValueError("Point at sphere centre")
        loads = toward[hit] * (self.k * (self.radius[hit] / r - 1.0))[:, None]
        return float(np.sum(loads * self.mode.phi[hit])), -float(loads[:, 2].sum())


def static(mode, scale, probe, depth_mm):
    if probe.mode is not mode or not 0 < scale < math.inf or not 0 <= depth_mm <= 0.6:
        raise ValueError("Invalid static comparison")

    def residual(x):
        return scale * mode.generalized(x) - probe.force(x, depth_mm)[0]

    x = brentq(residual, 0.0, max(0.01, depth_mm * 1.5), xtol=1.0e-13)
    return x, probe.force(x, depth_mm)[1]


class SpringState:
    """Implicit modal balance. Mass in kg, displacement in mm and loads in N."""

    def __init__(self, mode, n_per_unit, mass_kg, damping_ratio=0.1):
        self.mode = mode
        if not (
            0 < n_per_unit < math.inf
            and 0 < mass_kg < math.inf
            and 0 <= damping_ratio < math.inf
        ):
            raise ValueError("Invalid response coefficients")
        self.scale = n_per_unit
        self.inertia = mass_kg * 0.001  # kg to N s² / mm
        stiffness = (
            n_per_unit * (mode.generalized(1e-5) - mode.generalized(-1e-5)) / 2.0e-5
        )
        if stiffness <= 0:
            raise ValueError("Nonpositive tangent at rest")
        self.damping = 2.0 * damping_ratio * math.sqrt(self.inertia * stiffness)
        self.x = self.velocity = self.residual_n = self.boundary_n = 0.0
        self.memory = mode.extension(0.0)

    def step(self, dt_s, load=None, *, minimum=None):
        """One implicit update, with an optional unilateral lower stop in mm."""
        if minimum is not None and not math.isfinite(minimum):
            raise ValueError("Invalid stop")
        if not 0 < dt_s <= 0.005:
            raise ValueError("Invalid integration step")
        # Exact decay of the overstress with the end-of-step extension held.
        keep = math.exp(-dt_s / 0.115)

        def residual(x):
            v = (x - self.x) / dt_s
            spring = self.mode.generalized(x, self.memory)
            relaxed = self.mode.generalized(x)
            reaction = self.scale * (relaxed + keep * (spring - relaxed))
            applied = 0.0 if load is None else load(x)
            return (
                self.inertia * (v - self.velocity) / dt_s
                + self.damping * v
                + reaction
                - applied
            )

        size = max(0.01, 2 * abs(self.velocity) * dt_s)
        for _ in range(11):
            lo, hi = self.x - size, self.x + size
            if residual(lo) <= 0 <= residual(hi):
                break
            size *= 2
        else:
            raise RuntimeError("No local root of the spring balance")
        x = brentq(residual, lo, hi, xtol=1.0e-13)
        # Active set for x >= minimum. Recompute force and spring history
        # at the supported coordinate. Never pull a separating point back.
        self.boundary_n = 0.0
        if minimum is not None and x < minimum:
            x = minimum
            self.boundary_n = max(0.0, residual(x))
        self.residual_n = residual(x) - self.boundary_n
        if abs(self.residual_n) > 1.0e-8:
            raise RuntimeError("Unbalanced unilateral stop")
        self.velocity = (x - self.x) / dt_s
        self.memory += (1 - keep) * (self.mode.extension(x) - self.memory)
        self.x = x
        return x


def fixture_id(tissue):
    """Identify structural and material inputs, allowing round-off across CPUs."""
    h = hashlib.sha256(tissue.name.encode())
    for data in (tissue.rest, tissue.fixed, tissue.props, tissue.edges, tissue.spring):
        if data.dtype.kind == "f":
            # Numerical values within the same 1e-10 bin have the same identity.
            data = np.rint(data * 1e10).astype("<i8")
        h.update(np.ascontiguousarray(data).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Calibration:
    mode: Mode
    n_per_unit: float
    legacy_n_per_unit: float
    mass_kg: float
    damping_ratio: float

    def start(self):
        return SpringState(self.mode, self.n_per_unit, self.mass_kg, self.damping_ratio)


def calibrated(name, *, source=BASE / "benchmarks/spring-mode.json"):
    tissue = specimen(name)
    data = json.loads(source.read_text())
    if data["schema"] != "drillbench.central-springs/1":
        raise ValueError("Unknown calibration")
    row = data["models"][name]
    if (
        row["name"] != name
        or row["fixture"] != fixture_id(tissue)
        or set(row["fit"]) != {"fit_1", "fit_3", "fit_5"}
    ):
        raise ValueError("Calibration does not apply to this mesh")
    mode = Mode(tissue, row["shape"])
    if abs(mode.phi[mode.centre_index(2.0), 2] + 1.0) > 1.0e-9:
        raise ValueError("Invalid mode normalization")
    return Calibration(
        mode,
        row["n_per_unit"],
        row["legacy_n_per_unit"],
        row["mass_kg"],
        row["damping_ratio"],
    )
