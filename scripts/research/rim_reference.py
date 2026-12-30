"""Independent quasistatic tetrahedra under a fixed load and a unilateral lip.

The lip is rigid and horizontal. Interpolation points and loads follow the
undeformed footprint. Coordinates in mm, forces in N, elastic energy in N mm.
"""

import math

import numpy as np
from scipy import sparse
from scipy.optimize import nnls
from scipy.sparse.linalg import splu


def projected_step(compliance, weights, free_above_mm):
    """Return nonnegative sample forces making all updated lip gaps feasible.

    The free nodal motion lies above the lip by z before the correction. If
    compliance = L L.T, the dual is min ||L.T W.T p - inv(L) z|| for p>=0.
    Coincident samples can share a reaction. W.T p is the nodal reaction.
    """
    if np.max(weights @ free_above_mm) <= 0.0:
        return np.zeros(len(weights))
    lower = np.linalg.cholesky((compliance + compliance.T) * 0.5)
    return nnls(lower.T @ weights.T, np.linalg.solve(lower, free_above_mm))[0]


class Rim:
    def __init__(self, solid, ids, interpolation):
        if (
            ids.ndim != 2
            or not ids.size
            or ids.shape != interpolation.shape
            or ids.dtype.kind not in "iu"
            or np.min(ids) < 0
            or np.max(ids) >= len(solid.fixed)
            or not np.isfinite(interpolation).all()
            or interpolation.min() < -1e-11
            or not np.allclose(interpolation.sum(axis=1), 1.0, atol=1e-11, rtol=0)
        ):
            raise ValueError("Invalid lip interpolation")
        self.solid = solid
        nodes, ix = np.unique(ids.ravel(), return_inverse=True)
        w = np.zeros((len(ids), len(nodes)))
        np.add.at(
            w, (np.repeat(np.arange(len(ids)), ids.shape[1]), ix), interpolation.ravel()
        )
        used = np.any(w != 0, axis=0)
        self.weights = w[:, used]
        self.nodes = nodes[used]
        if np.any(solid.fixed[self.nodes]):
            raise ValueError("A supported point cannot be part of a free lip")
        self.index = np.searchsorted(solid.free, self.nodes * 3 + 2)
        self.zero = float((self.weights @ solid.points[self.nodes, 2]).max())

    @classmethod
    def sample(cls, solid, aperture):
        valid = np.isfinite(aperture.z.ravel())
        return cls(solid, aperture.ids[valid], aperture.interp[valid])

    def solve(self, applied_n, offset_mm, *, initial=None):
        solid = self.solid
        if (
            not 0 <= offset_mm < math.inf
            or applied_n.shape != solid.points.shape
            or not np.isfinite(applied_n).all()
            or np.any(applied_n[solid.fixed])
        ):
            raise ValueError("Invalid clearance or external load")
        x = solid.points.copy() if initial is None else initial.copy()
        if not np.array_equal(x[solid.fixed], solid.points[solid.fixed]):
            raise ValueError("Moving support")
        top = self.zero + offset_mm
        idx = solid.free
        w = self.weights
        count = len(self.index)
        unit = np.zeros((len(idx), 1 + count))
        unit[self.index, 1 + np.arange(count)] = 1.0
        corrections = 0
        for iteration in range(60):
            z = x[self.nodes, 2] - top
            gap = -w @ z
            if gap.min() < -1.0e-9:
                raise ValueError("Infeasible lip")
            energy, internal, j = solid.energy(x)
            r = (internal - applied_n).ravel()[idx]
            k = solid.tangent(x)[idx, :][:, idx].tocsc()
            unit[:, 0] = -r
            for shift in (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
                # A shifted Hessian changes the search direction only.
                h = k if not shift else k + shift * sparse.eye(len(idx), format="csc")
                modes = splu(h, permc_spec="MMD_AT_PLUS_A").solve(unit)
                trial = modes[:, 0]
                response = modes[:, 1:]
                try:
                    reactions = projected_step(
                        response[self.index], w, z + trial[self.index]
                    )
                except np.linalg.LinAlgError:
                    continue
                loads = w.T @ reactions
                res = r.copy()
                res[self.index] += loads
                error = float(np.linalg.norm(res))
                complement = float(np.abs(gap) @ reactions)
                if error < 1e-10 and complement < 1e-11:
                    return x, dict(
                        iterations=iteration,
                        shifts=corrections,
                        min_j=j,
                        energy_n_mm=energy,
                        residual_n=error,
                        complement_n_mm=complement,
                        gap_mm=max(0.0, float(gap.min())),
                        rim_mn=float(1000 * loads.sum()),
                        support_mn=float(internal[solid.fixed, 2].sum() * 1000),
                    )
                v = trial - response @ loads
                # For an active point, W v equals its gap. Evaluate the
                # reaction work separately so a roundoff-sized penetration
                # cannot reverse the sign of the final Newton direction.
                descent = float(res @ v - reactions @ np.maximum(gap, 0.0))
                if descent >= 0:
                    continue
                delta = np.zeros_like(x)
                delta.ravel()[idx] = v
                for back in range(25):
                    scale = 2.0 ** (-back)
                    y = x + scale * delta
                    try:
                        value, _, _ = solid.energy(y)
                    except ValueError:
                        continue
                    decrease = value - energy - np.sum(applied_n * (y - x))
                    if decrease <= 1e-4 * scale * descent + 1e-14:
                        x = y
                        corrections += int(shift > 0)
                        break
                else:
                    continue
                break
            else:
                raise RuntimeError("No feasible decreasing direction")
        raise RuntimeError("Rim did not reach equilibrium")
