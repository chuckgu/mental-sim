"""Frictionless ball and cannula pressure on tetrahedral surface triangles.

Lengths are mm. A quadratic penalty in normal overlap, integrated over
reference area, gives forces in N. The position gradient is minus the
force on tissue. Its sum is the force on the tool.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse

from .current import BORE, OUTER
from .lamina import RADIUS

ROUND_MM = 0.04  # assumed radius on both edges of the annular lip
PENALTY = 4.0  # numerical contact stiffness per reference area, N/mm^3


def rule(n):
    """Centroids of n^2 equal-area triangles in barycentric coordinates."""
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive subdivision count")
    i, j = np.triu_indices(n)
    a = np.stack((i, j - i, n - 1 - j), axis=1)
    # The second orientation is the first reflected about its shared edge.
    b = a[a[:, 2] > 0].copy()
    b[:, 2] -= 1
    return np.vstack((a + 1 / 3, b + 2 / 3)) / n


@dataclass(frozen=True, slots=True)
class Tool:
    point: np.ndarray
    tube_end: bool

    def __post_init__(self):
        if self.point.shape != (3,) or not np.isfinite(self.point).all():
            raise ValueError("Expected a finite Cartesian pose")

    @classmethod
    def ball(cls, tip):
        return cls(np.array(tip, float), False)

    @classmethod
    def tube(cls, mouth):
        return cls(np.array(mouth, float), True)

    @property
    def bottom(self):
        return self.point[2] if self.tube_end else self.point[2] - RADIUS

    def field(self, points, tangent=False):
        """Signed distance, outward unit normal and spatial normal derivative."""
        x = points - self.point
        if self.tube_end:
            return _annulus(x, tangent)
        r = np.linalg.norm(x, axis=1)
        if np.any(r <= 1e-12):
            raise ValueError("Undefined contact at the ball centre")
        n = x / r[:, None]
        h = None
        if tangent:
            h = (np.eye(3) - n[:, :, None] * n[:, None, :]) / r[:, None, None]
        return r - RADIUS, n, h


def _annulus(x, tangent):
    # Distance to a vertically extruded annulus with a flat end and rounded
    # inner and outer corners. Use local directions e_r and -e_z.
    rho = np.linalg.norm(x[:, :2], axis=1)
    side = np.where(rho < (BORE + OUTER) * 0.5, -1.0, 1.0)
    a = np.where(side > 0, rho - OUTER, BORE - rho) + ROUND_MM
    b = ROUND_MM - x[:, 2]
    cap = (a > 0) & (b > 0)
    radius = np.hypot(a, b)
    gap = np.where(cap, radius, np.maximum(a, b)) - ROUND_MM
    basis = np.zeros_like(x)
    basis[:, :2] = x[:, :2] / np.maximum(rho, 1e-12)[:, None]
    er = np.where(a >= b, side, 0.0)
    ez = np.where(a >= b, 0.0, -1.0)
    er[cap] = side[cap] * a[cap] / radius[cap]
    ez[cap] = -b[cap] / radius[cap]
    normal = er[:, None] * basis
    normal[:, 2] = ez
    if not tangent:
        return gap, normal, None
    # Curvature along a circle of latitude, including the bore's sign,
    # and along the rounded corner in the meridian.
    az = np.column_stack((-basis[:, 1], basis[:, 0], np.zeros(len(x))))
    h = (er / np.maximum(rho, 1e-12))[:, None, None] * az[:, :, None] * az[:, None, :]
    arc = ez[cap, None] * basis[cap]
    arc[:, 2] = -er[cap]
    h[cap] += arc[:, :, None] * arc[:, None, :] / radius[cap, None, None]
    return gap, normal, h


@dataclass(slots=True)
class Contact:
    energy_n_mm: float
    gradient: np.ndarray
    tangent: sparse.csr_matrix | None
    area_mm2: float
    overlap_mm: float

    @property
    def force_n(self):
        return self.gradient.sum(axis=0)


class Skin:
    def __init__(self, rest, faces, *, subdivisions=8, penalty=PENALTY):
        self.faces = np.asarray(faces, int)
        self.samples = rule(subdivisions)
        if (
            self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or not len(self.faces)
            or self.faces.min() < 0
            or self.faces.max() >= len(rest)
            or not 0.0 < penalty < np.inf
        ):
            raise ValueError("Invalid skin or contact stiffness")
        self.penalty = penalty
        self.nodes = np.unique(self.faces)
        a, b, c = rest[self.faces.T]
        self.area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * (
            0.5 / len(self.samples)
        )
        if not np.all(self.area > 0):
            raise ValueError("Degenerate skin element")

    def clear(self, x, tool):
        return bool(x[self.nodes, 2].max() <= tool.bottom)

    def _select(self, x, tool):
        if self.clear(x, tool):
            return np.empty(0, int)
        d = x[self.faces] - tool.point
        lo, hi = d.min(axis=1), d.max(axis=1)
        near = np.maximum(0.0, np.maximum(lo, -hi))
        if not tool.tube_end:
            keep = (near * near).sum(axis=1) < RADIUS**2
        else:
            r2 = (near[:, :2] ** 2).sum(axis=1)
            far2 = np.square(np.maximum(-lo[:, :2], hi[:, :2])).sum(axis=1)
            keep = (hi[:, 2] > 0) & (r2 < OUTER**2) & (far2 > BORE**2)
        return np.flatnonzero(keep)

    def contact(self, x, tool, tangent=False):
        """Integrate only active material points. No force outside the tool."""
        idx = self._select(x, tool)
        grad = np.zeros_like(x, dtype=float)
        nodes = self.faces[idx]
        xyz = (self.samples @ x[nodes]).reshape(-1, 3)
        gap, normal, h = tool.field(xyz, tangent)
        hit = np.flatnonzero(gap < 0.0)
        if not len(hit):
            return Contact(0.0, grad, None, 0.0, 0.0)
        tri, slot = np.divmod(hit, len(self.samples))
        area = self.area[idx[tri]]
        bary = self.samples[slot]
        n, g = normal[hit], gap[hit]
        scale = area * self.penalty
        weighted = scale * g
        active = nodes[tri]
        np.add.at(grad, active, bary[:, :, None] * (weighted[:, None] * n)[:, None, :])
        stiffness = None
        if tangent:
            # Sum W^T [k nn^T + k g Hess(g)] W over material points.
            block = scale[:, None, None] * (
                n[:, :, None] * n[:, None, :] + g[:, None, None] * h[hit]
            )
            a = np.einsum("ni,njk,nl->nijkl", bary, block, bary).transpose(
                0, 1, 2, 4, 3
            )
            dofs = (3 * active[:, :, None] + np.arange(3)).reshape(-1, 9)
            stiffness = sparse.coo_matrix(
                (
                    a.ravel(),
                    (np.repeat(dofs, 9, axis=1).ravel(), np.tile(dofs, (1, 9)).ravel()),
                ),
                shape=(x.size, x.size),
            ).tocsr()
        return Contact(
            0.5 * float(weighted @ g),
            grad,
            stiffness,
            float(area.sum()),
            -float(g.min()),
        )
