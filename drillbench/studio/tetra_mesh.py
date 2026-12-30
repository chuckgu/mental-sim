"""Synthetic elastic volumes in mm, shared by Studio and the CPU reference.

Keep the mesh builder independent of the GPU and simulator environments.
"""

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


def _edges(x, cells):
    points = x[cells]
    return (points[:, 1:] - points[:, :1]).transpose((0, 2, 1))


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


def _spokes(n, m):
    """Consistent triangulation of extruded fans, including the ring seam."""
    result = []
    for j in range(n - 1):
        base = j * (m + 1)
        for i in range(m):
            a, b = sorted((base + i, base + (i + 1) % m))
            c = base + m
            d, e, f = (v + m + 1 for v in (a, b, c))
            result.extend(((a, b, c, f), (a, b, e, f), (a, d, e, f)))
    return result


def volume(tissue):
    p = tissue.rest.copy()
    fixed = tissue.fixed.copy()
    radius = float(tissue.props[0, 1])
    if not np.all(tissue.props[:, 1] == radius):
        raise ValueError("Reference assumes one contact radius per structure")
    if tissue.name == "ligament":
        cells = bricks(np.arange(len(p)).reshape(2, 21, 22))
        density = 1142.0
    elif tissue.name == "dura":
        # Hollow legacy surface. An inward 0.32 mm wall is a modelling assumption.
        outer = p.reshape(22, 24, 3)
        radial = outer - outer.mean(axis=1, keepdims=True)
        inner = outer - 0.32 * radial / np.linalg.norm(radial, axis=-1, keepdims=True)
        p = np.concatenate((p, inner.reshape(-1, 3)))
        fixed = np.tile(fixed, 2)
        ring = np.arange(len(p)).reshape(2, 22, 24)
        cells = bricks(np.concatenate((ring, ring[:, :, :1]), axis=2))
        density = 1174.0
    elif tissue.name == "nerve":
        cells = _spokes(25, 10)
        density = 1075.0
    elif tissue.name == "muscle":
        cells = _spokes(20, 14)
        # Use the same reference density as the block for this artificial flank.
        density = 1142.0
    else:
        raise ValueError("Unknown reference")
    return Fixture(p, orient(p, cells), fixed, density, radius)
