"""Displacement-controlled full-volume reference, in N and mm.

Only the vector-valued *average* displacement of the gripped material is
specified. Eliminate one node rather than imposing a rigid disk. At each
station the reaction is recovered from all free nodal energy gradients.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


@dataclass(frozen=True, slots=True)
class Equilibrium:
    points: np.ndarray
    force_n: np.ndarray
    energy_n_mm: float
    min_j: float
    residual_n: float
    constraint_mm: float
    iterations: int


def _descent(a, rhs):
    """Apply a positive shift only to a trial step, never to the residual."""
    scale = np.max(np.abs(a.diagonal()))
    for shift in (0.0, 1e-6, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0):
        h = (
            a
            if shift == 0
            else a + sparse.eye(a.shape[0], format="csc") * (shift * scale)
        )
        try:
            factor = splu(
                h,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        except RuntimeError:
            continue
        if (factor.U.diagonal() <= 0).any() or not np.array_equal(
            factor.perm_r, factor.perm_c
        ):
            continue
        dx = factor.solve(rhs)
        if np.isfinite(dx).all() and dx @ rhs > 0:
            return dx
    raise ArithmeticError("No descending constrained direction")


class Constraint:
    def __init__(self, solid, weights):
        w = np.asarray(weights, float)
        if (
            w.shape != solid.fixed.shape
            or not np.isfinite(w).all()
            or w.min() < 0
            or abs(w.sum() - 1.0) > 1e-12
            or w[solid.fixed].any()
        ):
            raise ValueError("Expected normalized weights on free nodes")
        self.solid = solid
        self.weights = w.copy()
        self.norm2 = float(w @ w)
        # A change in each non-pivot coordinate induces the opposite
        # weighted change in the corresponding pivot coordinate.
        pivot = np.argmax(w)
        dof = solid.free[solid.free // 3 != pivot]
        use = w[dof // 3] > 0
        rows = np.r_[dof, 3 * pivot + dof[use] % 3]
        cols = np.r_[np.arange(len(dof)), np.flatnonzero(use)]
        values = np.r_[np.ones(len(dof)), -w[dof[use] // 3] / w[pivot]]
        self.kernel = sparse.csr_matrix(
            (values, (rows, cols)), shape=(solid.points.size, len(dof))
        )

    def balance(self, target_mm, initial=None):
        s = self.solid
        w = self.weights
        target = np.asarray(target_mm, float)
        seed = s.points if initial is None else np.asarray(initial, float)
        if (
            target.shape != (3,)
            or not np.isfinite(target).all()
            or seed.shape != s.points.shape
            or not np.array_equal(seed[s.fixed], s.points[s.fixed])
            or not np.isfinite(seed).all()
        ):
            raise ValueError("Invalid target or support")
        x = seed + (w[:, None] / self.norm2) * (target - w @ (seed - s.points))
        p = self.kernel
        for iteration in range(50):
            energy, g, j = s.energy(x)
            f = w @ g / self.norm2
            residual = float(np.linalg.norm((g - w[:, None] * f)[~s.fixed]))
            if residual < 1e-10:
                error = float(np.linalg.norm(w @ (x - s.points) - target))
                if error > 1e-9:
                    raise ArithmeticError("The prescribed mean position drifted")
                return Equilibrium(x, f, energy, j, residual, error, iteration)
            r = p.T @ g.ravel()
            a = (p.T @ (s.tangent(x) @ p)).tocsc()
            v = _descent(a, -r)
            step = (p @ v).reshape(x.shape)
            slope = float(v @ r)
            for backtrack in range(24):
                dt = 2.0 ** (-backtrack)
                y = x + dt * step
                try:
                    trial, h, _ = s.energy(y)
                except ValueError:
                    continue
                if trial - energy <= 1e-4 * dt * slope or (
                    abs(trial - energy) < 2e-13
                    and np.linalg.norm(p.T @ h.ravel()) < np.linalg.norm(r)
                ):
                    x = y
                    break
            else:
                raise ArithmeticError("Constrained line search failed")
        raise ArithmeticError("Constrained iteration limit")

    def trace(self, unit, depths):
        """Continue from the undeformed state. Bisect failed increments."""
        unit = np.asarray(unit, float)
        depths = np.asarray(depths, float)
        if (
            unit.shape != (3,)
            or not abs(np.linalg.norm(unit) - 1.0) < 1e-12
            or depths.ndim != 1
            or not np.isfinite(depths).all()
            or not np.all(np.diff(np.r_[0.0, depths]) > 0)
        ):
            raise ValueError("Expected a unit direction and increasing stations")
        x = self.solid.points
        previous = 0.0
        rate = 0.0
        step = 0.25
        for target in depths:
            while previous < target:
                stop = min(previous + step, target)
                try:
                    result = self.balance(unit * stop, x + (stop - previous) * rate)
                except (ArithmeticError, ValueError) as e:
                    if stop - previous <= 0.001:
                        raise ArithmeticError(
                            f"No equilibrium at {stop:g} mm ({e})"
                        ) from e
                    step = (stop - previous) / 2
                    continue
                rate = (result.points - x) / (stop - previous)
                x = result.points
                previous = stop
                step = min(0.25, step * 2.0)
            yield result
