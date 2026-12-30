"""Independent equilibrium of the tetrahedral elastic energy under a dead load.

Coordinates in mm. Forces in N. No time discretization, contact or inertia.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


class Solid:
    def __init__(self, mesh, material):
        self.points = mesh.points_mm.copy()
        self.cells = mesh.cells
        self.fixed = mesh.fixed
        mu, lam = material.lame_pa
        self.mu = mu * 1e-6
        self.bulk = (mu + lam) * 1e-6
        x = self.points[self.cells]
        base = x[:, 1:] - x[:, :1]
        self.volume = np.linalg.det(base) / 6.0
        if not np.all(self.volume > 0):
            raise ValueError("Non-positive rest volume")
        grad = np.linalg.inv(base).transpose(0, 2, 1)
        self.grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
        self.dofs = 3 * self.cells[:, :, None] + np.arange(3, dtype=np.int32)
        self.free = np.flatnonzero(np.repeat(~self.fixed, 3))

    def _terms(self, x):
        f = x[self.cells].transpose(0, 2, 1) @ self.grad
        j = np.linalg.det(f)
        if not np.isfinite(j).all() or j.min() <= 0:
            raise ValueError("Invalid deformed volume")
        cof = np.linalg.inv(f).transpose(0, 2, 1) * j[:, None, None]
        beta = self.bulk * (j - 1.0) - self.mu
        return f, j, cof, beta

    def energy(self, x):
        f, j, cof, beta = self._terms(x)
        # Compressible stable neo-Hookean material, Lamé to energy conversion.
        density = 0.5 * self.mu * ((f * f).sum(axis=(1, 2)) - 3.0)
        density += (j - 1.0) * (0.5 * self.bulk * (j - 1.0) - self.mu)
        stress = (self.mu * f + beta[:, None, None] * cof) * self.volume[:, None, None]
        g = self.grad @ stress.transpose(0, 2, 1)
        vector = np.bincount(self.dofs.ravel(), weights=g.ravel(), minlength=x.size)
        return float(self.volume @ density), vector.reshape(x.shape), float(j.min())

    def tangent(self, x):
        _, j, cof, beta = self._terms(x)
        # Block (a,b) is the derivative of elastic force at a w.r.t. node b.
        normals = self.grad @ cof.transpose(0, 2, 1)
        outer = np.einsum("nai,nbk->naibk", normals, normals)
        geom = (beta / j)[:, None, None, None, None]
        block = self.bulk * outer + geom * (outer - outer.swapaxes(1, 3))
        inner = self.grad @ self.grad.transpose(0, 2, 1)
        block += (
            self.mu * inner[:, :, None, :, None] * np.eye(3)[None, None, :, None, :]
        )
        stiffness = (block.reshape(-1, 12, 12) * self.volume[:, None, None]).ravel()
        dofs = self.dofs.reshape(-1, 12)
        k = sparse.coo_matrix(
            (
                stiffness,
                (np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, (1, 12)).ravel()),
            ),
            shape=(x.size, x.size),
        )
        return k.tocsr()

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
