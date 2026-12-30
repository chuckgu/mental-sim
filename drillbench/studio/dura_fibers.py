"""An optional tension-only network for the synthetic dural wall.

Axes follow the tube longitudinally and circumferentially. Numbers are
stress-curve parameters in MPa from Cavelier et al. (2023), Table 3, Lu-LP
and Lu-C. Transplanting them to a model material is a sensitivity assumption.
"""

import math

import numpy as np
from scipy import sparse

from .tetra_solid import Solid


G0 = np.array([4.85, 0.71])
ALPHA = np.array([22.20, 19.84])


def law(stretch, axis, mu, bulk):
    """Additional energy density, nominal stress and tangent on active fibres.

    For a traction-free uniaxial extension of the stable matrix, the two
    lateral stretches r obey J=lambda*r^2=1+(mu/bulk)*(1-1/lambda).
    Remove precisely that 1D matrix potential from the target potential.
    """
    g = G0[axis]
    a = ALPHA[axis]
    t = a * np.log(stretch)
    u, v = np.expm1(t), np.expm1(-0.5 * t)
    w = 2 * g / (a * a) * (u + 2 * v)
    p = 2 * g / (a * stretch) * (u - v)
    k = 2 * g / (a * stretch * stretch) * ((a - 1) * (u + 1) + (0.5 * a + 1) * (v + 1))
    b = mu / bulk
    delta = stretch - 1.0
    j = 1.0 + b * (delta / stretch)
    w0 = mu * delta**2 * (0.5 + 1 / stretch - 0.5 * b / stretch**2)
    p0 = mu * (stretch - j / stretch**2)
    k0 = mu * (1 + 2 * j / stretch**3 - b / stretch**4)
    return w - w0, p - p0, k - k0


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(length < 1.0e-10):
        raise ValueError("Degenerate ring frame")
    return x / length


def tube_axes(points, cells):
    """Reference frames of the hollow wall with 22 rings and 24 sectors."""
    if points.shape != (2 * 22 * 24, 3):
        raise ValueError("Expected the dural volume")
    centres = points[: 22 * 24].reshape(22, 24, 3).mean(axis=1)
    where = (cells // 24) % 22
    i = where.min(axis=1)
    if np.any(where.max(axis=1) != i + 1):
        raise ValueError("Expected neighbouring rings")
    direction = unit(centres[i + 1] - centres[i])
    ray = points[cells].mean(axis=1) - centres[i]
    return np.stack((direction, unit(np.cross(direction, ray))), axis=1)


class Reinforced:
    """Parallel contributions to a copy of the matrix energy and tangent."""

    def __init__(self, base, axes, slack):
        if (
            not isinstance(base, Solid)
            or not 0.0 <= slack < math.inf
            or axes.shape != (len(base.cells), 2, 3)
            or not np.allclose(
                axes @ axes.transpose(0, 2, 1), np.eye(2), atol=1.0e-12, rtol=0.0
            )
        ):
            raise ValueError(
                "Expected a matrix, non-negative slack and orthonormal axes"
            )
        self.base = base
        self.fixed, self.points, self.free = base.fixed, base.points, base.free
        self.axes = axes.copy()
        self.engage = 1.0 + slack
        self.grad = axes @ base.grad.transpose(0, 2, 1)

    def _current(self, x):
        # |F a|² = 1 + (2a + du a) · du a. The rest length is exactly one.
        # A positive width dead band here would introduce a traction jump
        # on unloading, when hundreds of points cross it simultaneously.
        u = self.grad @ (x - self.points)[self.base.cells]
        length = np.sqrt(np.maximum(0.0, 1.0 + ((2.0 * self.axes + u) * u).sum(axis=2)))
        return self.axes + u, length

    def stretches(self, x):
        return self._current(x)[1]

    def _active(self, x):
        b = self.base
        current, stretch = self._current(x)
        cell, axis = np.nonzero(stretch > self.engage)
        length = stretch[cell, axis]
        n = current[cell, axis] / length[:, None]
        w, p, k = law(length / self.engage, axis, b.mu, b.bulk)
        weight = b.volume[cell]
        return (
            cell,
            self.grad[cell, axis],
            length,
            n,
            w * weight,
            p * weight / self.engage,
            k * weight / self.engage**2,
        )

    def energy(self, x):
        w, g, j = self.base.energy(x)
        cell, h, _, n, density, p, _ = self._active(x)
        if cell.size:
            local = h[:, :, None] * (p[:, None] * n)[:, None, :]
            g += np.bincount(
                self.base.dofs[cell].ravel(), weights=local.ravel(), minlength=x.size
            ).reshape(x.shape)
            w += float(density.sum())
        return w, g, j

    def tangent(self, x):
        matrix = self.base.tangent(x)
        cell, h, length, n, _, p, k = self._active(x)
        if not cell.size:
            return matrix
        # Radial and transverse derivatives of p*n, with the same active set.
        a = p / length
        dp = (
            a[:, None, None] * np.eye(3)
            + (k - a)[:, None, None] * n[:, :, None] * n[:, None, :]
        )
        terms = np.einsum("ia,ib,ijk->iajbk", h, h, dp)
        dofs = self.base.dofs[cell].reshape(-1, 12)
        ij = (np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, (1, 12)).ravel())
        correction = sparse.coo_matrix((terms.ravel(), ij), shape=matrix.shape)
        return matrix + correction.tocsr()


def reinforce(body, slack):
    """Add before loading. The initial inactive tangent, mass and damping persist."""
    b = body.solid
    if (
        body.name != "dura"
        or type(b) is not Solid
        or body.tools
        or body.peak_mm
        or not np.array_equal(body.rest, body.x)
    ):
        raise ValueError("Expected a fresh dural specimen")
    body.solid = Reinforced(b, tube_axes(b.points, b.cells), slack)
