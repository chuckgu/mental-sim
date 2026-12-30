"""Independent checks of a synthetic indentation experiment in physical units."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class Elastic:
    """Isotropic reference coupon. No tissue stiffness is inferred from video."""

    kpa: float = 100.0
    nu: float = 0.45

    def __post_init__(self):
        if not math.isfinite(self.kpa) or self.kpa <= 0 or not 0.0 <= self.nu < 0.5:
            raise ValueError("Expected finite stiffness and compressible elasticity")

    @property
    def lame_pa(self):
        u = self.nu
        mu = 1000 * self.kpa / (2 * (1 + u))
        return mu, 2 * mu * u / (1 - 2 * u)


def hertz_n(material, radius_mm, depth_mm):
    if not math.isfinite(radius_mm + depth_mm) or radius_mm <= 0 or depth_mm < 0:
        raise ValueError("Invalid sphere radius or displacement")
    eff = material.kpa * 0.001 / (1 - material.nu**2)  # N/mm2
    return 4 / 3 * eff * depth_mm * math.sqrt(radius_mm * depth_mm)


def bonded_n(material, radius_mm, depth_mm, thickness_mm):
    """Dimitriadis finite-thickness series. Assume frictionless, bonded, small strain."""
    load = hertz_n(material, radius_mm, depth_mm)
    if not thickness_mm > 0 or not math.isfinite(thickness_mm):
        raise ValueError("Expected positive thickness")
    x = math.sqrt(radius_mm * depth_mm) / thickness_mm
    n = material.nu
    a = -(1.2876 - 1.4678 * n + 1.3442 * n * n) / (1 - n)
    b = (0.6387 - 1.0277 * n + 1.5164 * n * n) / (1 - n)
    p = math.pi
    # Use the compressible polynomial, including its signed fourth coefficient.
    c1 = -2 * a / p
    c2 = c1 * c1
    c3 = -8 * (a**3 + 4 * p**2 * b / 15) / p**3
    c4 = 16 * a * (a**3 + 3 * p**2 * b / 5) / p**4
    return load * (1 + x * (c1 + x * (c2 + x * (c3 + x * c4))))


def reaction(points_m, centre_m, radius_m, stiffness_n_m):
    """Normal reaction on a frictionless sphere from final node positions, in N."""
    v = np.asarray(centre_m, float) - np.asarray(points_m, float)
    d = np.linalg.norm(v, axis=1)
    if (
        v.shape[1:] != (3,)
        or not (np.isfinite(d) & (d > 0.0)).all()
        or not radius_m > 0.0
        or not stiffness_n_m > 0.0
    ):
        raise ValueError("Degenerate sphere contact")
    hit = d < radius_m
    return (stiffness_n_m * (radius_m / d[hit] - 1)) @ v[hit]


def _edges(x, cells):
    points = x[cells]
    return (points[:, 1:] - points[:, :1]).transpose((0, 2, 1))


class Support:
    """Static support force from a separate float64 evaluation of tetrahedral stress.

    Positions in m, Lamé parameters in Pa. Integrate the energy derivative under
    a common translation of all clamped nodes. This excludes damping and inertia.
    """

    def __init__(self, ref_m, cells, fixed, material):
        x = np.asarray(ref_m, dtype=float)
        e = np.asarray(cells, dtype=np.int32)
        mask = np.asarray(fixed, bool)
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or not np.isfinite(x).all()
            or mask.shape != x.shape[:1]
            or not mask.any()
            or e.ndim != 2
            or e.shape[1] != 4
            or not len(e)
            or e.min() < 0
            or e.max() >= len(x)
        ):
            raise ValueError("Invalid volumetric mesh")
        d = _edges(x, e)
        det = np.linalg.det(d)
        if np.any(det <= 0):
            raise ValueError("Expected oriented, nondegenerate tetrahedra")
        self.cells = e
        self.det = det
        self.shape = x.shape
        t = mask[e].astype(float)
        touched = (t.sum(axis=1) > 0) & (t.sum(axis=1) < 4)
        if not touched.any():
            raise ValueError("Isolated support")
        self.boundary = e[touched]
        self.inverse = np.linalg.inv(d[touched])
        weights = (t[touched, 1:] - t[touched, :1]) * (det[touched, None] / 6.0)
        self.gradient = np.einsum("ni,nij->nj", weights, self.inverse)
        self.material = material

    def _positions(self, current_m):
        q = np.asarray(current_m, float)
        if q.shape != self.shape or not np.isfinite(q).all():
            raise ValueError("Expected all mesh positions")
        return q

    def min_j(self, current_m):
        q = self._positions(current_m)
        return float(np.min(np.linalg.det(_edges(q, self.cells)) / self.det))

    def force(self, current_m):
        f = _edges(self._positions(current_m), self.boundary) @ self.inverse
        j = np.linalg.det(f)
        if np.any(j <= 0):
            raise ValueError("Inverted tetrahedron at the support")
        mu, lam = self.material.lame_pa
        cof = j[:, None, None] * np.linalg.inv(f).transpose((0, 2, 1))
        stress = mu * f + ((lam + mu) * (j - 1) - mu)[:, None, None] * cof
        return np.einsum("nij,nj->i", stress, self.gradient)


@dataclass(frozen=True, slots=True)
class Fixture:
    """Millimetre geometry. The sphere centre moves down the line x=y=0."""

    points_mm: np.ndarray
    cells: np.ndarray
    fixed: np.ndarray
    density_kg_m3: float = 1142.0
    node_radius_mm: float = 0.0

    def touch_z(self, radius_mm):
        radial2 = (self.points_mm[:, :2] ** 2).sum(axis=1)
        z2 = (radius_mm + self.node_radius_mm) ** 2 - radial2
        inside = z2 >= 0
        if not inside.any():
            raise ValueError("No point under the tip")
        return float(np.max(self.points_mm[inside, 2] + np.sqrt(z2[inside])))


def orient(p, cells):
    """Force a positive reference volume without changing cell connectivity."""
    e = np.asarray(cells, np.int32).reshape((-1, 4)).copy()
    det = np.linalg.det(_edges(np.asarray(p, float), e))
    if np.any(abs(det) < 1e-10):
        raise ValueError("Degenerate tetrahedron")
    flip = det < 0
    e[flip, :2] = e[flip, 1::-1]
    return e


def bricks(nodes):
    """Split each brick into a central tetrahedron and four corner pyramids.

    Alternating parity gives every shared quad a matching diagonal.
    """
    points = np.asarray(nodes, np.int32)
    ijk = np.indices(np.subtract(points.shape, 1), dtype=np.int32).reshape(3, -1).T
    parity = ijk.sum(axis=1) % 2
    corners = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
    grid = points[tuple((ijk[:, None, :] + corners).transpose(2, 0, 1))]
    group = np.arange(8)[corners.sum(axis=1) % 2 == 0]
    ids = np.empty((5, 4), np.int32)
    ids[0] = group
    ids[1:, 0] = 7 - group
    ids[1:, 1:] = ids[1:, :1] ^ [1, 2, 4]
    # Reflect one axis in odd bricks.
    return np.take_along_axis(
        grid, ids.reshape(1, -1) ^ parity[:, None], axis=1
    ).reshape(-1, 4)


def block(pitch_mm=0.5, width_mm=10.0, thickness_mm=10.0):
    """Square slab with a fixed base and free sides."""
    if not pitch_mm > 0 or not width_mm > 0 or not thickness_mm > 0:
        raise ValueError("Positive block dimensions required")
    nx, nz = round(width_mm / pitch_mm), round(thickness_mm / pitch_mm)
    if (
        nx < 2
        or nx % 2
        or nz < 1
        or abs(nx * pitch_mm - width_mm) > 1e-8
        or abs(nz * pitch_mm - thickness_mm) > 1e-8
    ):
        raise ValueError("Grid must span the specimen and hit its centre")
    axis = np.linspace(-width_mm / 2, width_mm / 2, nx + 1)
    p = np.stack(
        np.meshgrid(axis, axis, np.linspace(-thickness_mm, 0, nz + 1), indexing="ij"),
        axis=-1,
    )
    cells = bricks(np.arange(p.size // 3).reshape(p.shape[:3]))
    p = p.reshape(-1, 3)
    return Fixture(p, orient(p, cells), p[:, 2] == -thickness_mm)
