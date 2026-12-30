"""Stable compressible neo-Hookean volume in mm, N and N·mm."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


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


def descent(a, rhs):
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
