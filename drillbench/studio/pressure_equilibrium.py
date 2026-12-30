"""Static comparison on isolated specimens. Never updates the live engine."""

from copy import copy
from dataclasses import dataclass
import math
import numpy as np
from scipy.sparse.linalg import splu

from .hydraulics import MMHG_PA


class Loaded:
    """Static total potential U + p (H - H_ref), with pressure in N/mm²."""

    def __init__(self, solid, patch, pressure_mmhg):
        if not math.isfinite(pressure_mmhg):
            raise ValueError("Invalid pressure")
        self.p = pressure_mmhg * MMHG_PA * 1.0e-6
        self.patch, self.solid = patch, solid
        self.free, self.fixed, self.points = solid.free, solid.fixed, solid.points
        self.reference = patch.integrate(self.points).height_mm3

    def energy(self, x):
        value, g, j = self.solid.energy(x)
        field = self.patch.integrate(x)
        value += self.p * (field.height_mm3 - self.reference)
        return value, g + self.p * field.gradient, j

    def tangent(self, x):
        pressure = self.patch.integrate(x, tangent=True)
        return self.solid.tangent(x) + self.p * pressure.hessian


@dataclass(frozen=True, slots=True)
class State:
    x: np.ndarray
    extra_mm3: float
    resultant_n: tuple
    energy_n_mm: float
    residual_n: float
    min_j: float
    iterations: int
    positive: bool


def _positive(h):
    """Sufficient local check on the final constrained, unshifted tangent."""
    err = h - h.T
    if err.nnz and abs(err.data).max() > 1.0e-10:
        return False
    try:
        factor = splu(
            h.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
    except RuntimeError:
        return False
    return bool(
        np.array_equal(factor.perm_r, factor.perm_c) and (factor.U.diagonal() > 0).all()
    )


def solve(body, patch, pressure_mmhg, *, initial=None):
    if body.tools or not np.array_equal(body.x, body.rest):
        raise ValueError("Expected an isolated, unloaded specimen")
    trial = copy(body)
    load = trial.solid = Loaded(body.solid, patch, pressure_mmhg)
    result = trial.solve((), initial=initial)
    x = result.x
    U, g, j = body.solid.energy(x)
    field = patch.integrate(x)
    applied = field.load_n(pressure_mmhg)
    free = load.free
    residual = float(np.linalg.norm((g - applied).ravel()[free]))
    extra = load.reference - field.height_mm3
    if not math.isclose(
        result.total_n_mm, U - load.p * extra, abs_tol=1.0e-11, rel_tol=1.0e-10
    ):
        raise ArithmeticError("Pressure potential mismatch")
    return State(
        x,
        float(extra),
        tuple(map(float, applied.sum(0))),
        # Stored energy relative to the same discretized reference shape.
        U - body.solid.energy(body.rest)[0],
        residual,
        j,
        result.iterations,
        _positive(load.tangent(x)[free, :][:, free]),
    )
