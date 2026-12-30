"""Independent equilibrium of the tetrahedral elastic energy under a dead load.

Coordinates in mm. Forces in N. No time discretization, contact or inertia.
"""

import numpy as np
from scipy.sparse.linalg import spsolve


from drillbench.studio.tetra_solid import Solid as ElasticSolid


class Solid(ElasticSolid):
    """Independent dead-load equilibrium for the common tetrahedral energy."""

    def balance(self, applied_n, *, initial=None):
        if (
            applied_n.shape != self.points.shape
            or not np.isfinite(applied_n).all()
            or np.any(applied_n[self.fixed])
        ):
            raise ValueError("Invalid nodal load")
        x = self.points.copy() if initial is None else initial.copy()
        if not np.array_equal(x[self.fixed], self.points[self.fixed]):
            raise ValueError("Moving support")
        idx = self.free
        for iteration in range(45):
            u, f, j = self.energy(x)
            r = (f - applied_n).ravel()[idx]
            residual = float(np.linalg.norm(r))
            if residual < 1.0e-10:
                return x, dict(
                    iterations=iteration,
                    min_j=j,
                    residual_n=residual,
                    energy_n_mm=u,
                    support_mn=float(f[self.fixed, 2].sum() * 1.0e3),
                )
            tangent = self.tangent(x)[idx, :][:, idx]
            step = np.zeros_like(x)
            v = spsolve(tangent, -r, permc_spec="MMD_AT_PLUS_A")
            descent = float(r @ v)
            if not descent < 0:
                raise RuntimeError("The static Newton direction is not descending")
            step.ravel()[idx] = v
            # Reject a step crossing J=0, or increasing total potential.
            for k in range(24):
                scale = 2.0 ** (-k)
                trial = x + scale * step
                try:
                    w, g, _ = self.energy(trial)
                except ValueError:
                    continue
                change = w - u - np.sum(applied_n * (trial - x))
                if (
                    change <= 1.0e-4 * scale * descent
                    or abs(change) < 2.0e-13
                    and np.linalg.norm((g - applied_n).ravel()[idx]) < residual
                ):
                    x = trial
                    break
            else:
                raise RuntimeError("Static line search failed")
        raise RuntimeError("Failed to reach static equilibrium")
