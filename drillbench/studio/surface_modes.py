"""Keep the calibrated central springs, add independent lip shape changes.

The retained unknowns are upward displacements in mm. The original spring
coordinate increases downward. Fixed centres, vertical traction only.
"""

from dataclasses import dataclass
import json
import math

import numpy as np
from scipy.linalg import eigh, solve_triangular
from scipy.optimize import brentq, nnls

from ..atlas import BASE
from .mouth_patch import above
from .spring_mode import calibrated, fixture_id


def load_basis(tissue, source=BASE / "benchmarks/rim-basis.json"):
    from .current import OUTER

    data = json.loads(source.read_text())
    if data["schema"] != "drillbench.rim-basis/1":
        raise ValueError("Unknown aperture basis")
    d = data["models"][tissue.name]
    if d["fixture"] != fixture_id(tissue) or d["outer_mm"] != OUTER:
        raise ValueError("Aperture is not registered to this fixture")
    nodes = np.asarray(d["nodes"])
    if (
        not nodes.size
        or nodes.ndim != 1
        or nodes.dtype.kind not in "iu"
        or nodes.min() < 0
        or nodes.max() >= len(tissue.rest)
        or not np.array_equal(nodes, np.unique(nodes))
        or np.any(tissue.fixed[nodes])
    ):
        raise ValueError("Invalid aperture nodes")
    matrices = []
    for key in ("stiff_n_mm", "mass_kg"):
        m = np.asarray(d[key], float)
        if (
            m.shape != (nodes.size, nodes.size)
            or not np.isfinite(m).all()
            or not np.array_equal(m, m.T)
            or np.linalg.eigvalsh(m).min() <= 0
        ):
            raise ValueError(
                "Aperture matrices must be symmetric and positive definite"
            )
        matrices.append(m)
    return nodes, *matrices


@dataclass(frozen=True, slots=True)
class Balance:
    y: np.ndarray
    reaction_n: np.ndarray
    normal_mn: float
    gap_mm: float
    residual_n: float
    complement_n_mm: float


class Projection:
    """Projection onto all linear gap inequalities in the tangent metric."""

    def __init__(self, matrix, constraints):
        self.lower = np.linalg.cholesky(matrix)
        self.inverse = np.linalg.solve(matrix, np.eye(len(matrix)))
        self.w = constraints
        self.directions = solve_triangular(self.lower, constraints.T, lower=True)

    def contact(self, free, heights):
        relative = free - heights
        gap = -self.w @ relative
        if gap.min() >= 0.0:
            return free, np.zeros_like(free), float(gap.min()), 0.0
        p, _ = nnls(self.directions, self.lower.T @ relative)
        reaction = self.w.T @ p
        y = free - self.inverse @ reaction
        gap = self.w @ (heights - y)
        return y, reaction, float(gap.min()), float(np.abs(gap) @ p)


class TissueSurface:
    def __init__(self, name, *, quadrature=1):
        if quadrature not in (1, 2):
            raise ValueError("Unknown lip quadrature")
        fit = calibrated(name)
        self.spring = fit.start()
        t = fit.mode.tissue
        self.nodes, k, m = load_basis(t)
        self.axis = a = fit.mode.phi[self.nodes, 2]
        self.dual = d = k @ a / (a @ k @ a)
        separate = np.eye(len(a)) - np.outer(a, d)
        self.shape = separate.T @ k @ separate
        self.mass = separate.T @ (
            m * 0.001
        ) @ separate + self.spring.inertia * np.outer(d, d)
        self.stiffness = (
            self.spring.scale
            * (fit.mode.generalized(1e-5) - fit.mode.generalized(-1e-5))
            / 2e-5
        )
        self.tangent = self.shape + self.stiffness * np.outer(d, d)
        omega2, columns = eigh(self.tangent, self.mass)
        if omega2.min() <= 0.0:
            raise ValueError("Unstable aperture at rest")
        dual = self.mass @ columns
        self.damping = (dual * (2 * fit.damping_ratio * np.sqrt(omega2))) @ dual.T

        i = quadrature
        self.mouth = u = above(t, sectors=64 * i, rings=12 * i, lip=4 * i + 1)
        self.valid = valid = np.isfinite(u.z.ravel())
        self.top = float(u.z.max())
        self.rest_z = t.rest[self.nodes, 2]
        idx = np.searchsorted(self.nodes, u.ids[valid])
        self.weights = u.weights[:, self.nodes]
        if (
            idx.max() >= len(a)
            or not np.array_equal(self.nodes[idx], u.ids[valid])
            or not np.allclose(self.weights.sum(1), u.fraction, rtol=0.0, atol=1.0e-12)
        ):
            raise ValueError("Incomplete interpolation stencil")
        self.rim = np.zeros((len(idx), len(a)))
        np.add.at(self.rim, (np.arange(len(idx))[:, None], idx), u.interp[valid])
        self.rest_heights = self.top - self.rest_z
        self.static = Projection(self.tangent, self.rim)

    def gap(self, y, offset):
        return float((self.rim @ (self.rest_heights - y)).min() + offset)

    def _blocked(self, y, offset):
        # The datum is the highest point under the rim. Subtract the rest
        # sample before adding offset to avoid creating loads at r/2.
        u = self.mouth
        gaps = np.full(u.z.size, np.inf)
        gaps[self.valid] = self.top - u.z.ravel()[self.valid] - self.rim @ y
        clearance = gaps.reshape(u.z.shape).min(axis=1) + offset
        return np.clip(1.0 - 2.0 * clearance / u.bore, 0.0, 1.0)

    def sectors(self, y, offset):
        """Open fraction at each azimuth, including the missing surface area."""
        return 1.0 - self._blocked(y, offset) * self.mouth.fraction

    def loading(self, y, offset):
        u = self.mouth
        blocked = self._blocked(y, offset)
        weights = blocked @ self.weights
        total = float(weights.sum())
        s = 1.0 - total / u.sectors
        if s == 1.0:
            return s, np.zeros_like(weights)
        return (0.0 if s < 1e-12 else s), weights / total

    def central_force(self, x, keep=0.0):
        h = self.spring
        r = h.mode.generalized(x)
        if keep:
            r += keep * (h.mode.generalized(x, h.memory) - r)
        return h.scale * r

    def restoring(self, y):
        return self.shape @ y + self.dual * self.central_force(float(self.dual @ y))

    def equilibrium(self, force, offset_mm):
        return self._solve(force, offset_mm, self.static, self.tangent, 0.0)

    def _solve(self, force, offset_mm, projection, tangent, keep):
        if (
            force.shape != self.axis.shape
            or not np.isfinite(force).all()
            or not 0.0 <= offset_mm <= 1.0
        ):
            raise ValueError("Invalid surface load or clearance")
        heights = self.rest_heights + offset_mm
        d = self.dual
        start = projection.inverse @ force
        response = projection.inverse @ d

        def states(x):
            correction = self.stiffness * x - self.central_force(x, keep)
            return projection.contact(start + correction * response, heights)

        def error(x):
            return x - float(d @ states(x)[0])

        # The only nonlinear coordinate is the original calibrated spring.
        x0 = float(d @ projection.contact(start, heights)[0])
        f0 = error(x0)
        if abs(f0) < 1e-13:
            x = x0
        else:
            step = -math.copysign(max(1e-5, abs(f0)), f0)
            for i in range(19):
                x1 = x0 + step
                if error(x1) * f0 <= 0.0:
                    x = brentq(error, x0, x1, xtol=1.0e-13)
                    break
                step *= 2.0
            else:
                raise RuntimeError("No balanced central coordinate")
        y, r, gap, product = states(x)
        q = float(d @ y)
        residual = (
            tangent @ y
            + d * (self.central_force(q, keep) - self.stiffness * q)
            + r
            - force
        )
        err = float(np.linalg.norm(residual))
        if err > 1.0e-9 or gap < -1e-9 or product > 1e-10:
            raise RuntimeError("Unbalanced surface or penetration")
        return Balance(y, r, float(1000 * r.sum()), max(0.0, gap), err, product)
