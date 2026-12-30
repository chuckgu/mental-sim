"""Local geometry of a circular suction mouth above one deformable surface.

All distances are in mm. Planimetric samples follow material positions in z
and keep their original x,y. This small-motion approximation is local to the
reference centre. It does not create new volume sources in the MAC solver.
"""

import math

import numpy as np


def _project(points, faces, xy):
    """Find interpolating weights at fixed x,y on the uppermost triangle."""
    ids = np.zeros((len(xy), 3), int)
    bary = np.zeros((len(xy), 3))
    high = np.full(len(xy), -np.inf)
    for face in np.asarray(faces, int):
        tri = points[face]
        lo = tri[:, :2].min(axis=0)
        hi = tri[:, :2].max(axis=0)
        if np.any(hi < xy.min(axis=0)) or np.any(lo > xy.max(axis=0)):
            continue
        ij = np.flatnonzero(((xy >= lo - 1e-12) & (xy <= hi + 1e-12)).all(axis=1))
        if not len(ij):
            continue
        basis = tri[1:, :2] - tri[0, :2]
        if abs(np.linalg.det(basis)) < 1e-12:
            continue
        uv = (xy[ij] - tri[0, :2]) @ np.linalg.inv(basis)
        w = np.column_stack((1.0 - uv.sum(axis=1), uv))
        z = w @ tri[:, 2]
        select = (w.min(axis=1) >= -1e-12) & (z > high[ij])
        use = ij[select]
        high[use] = z[select]
        ids[use] = face
        bary[use] = w[select]
    return ids, bary, high


class Aperture:
    """Per-sector disk integral and samples across the width of the solid lip."""

    def __init__(self, points, faces, bore, outer, *, sectors=64, rings=12, lip=5):
        if not 0 < bore < outer < math.inf or sectors < 8 or rings < 1 or lip < 2:
            raise ValueError("Invalid tube geometry or quadrature")
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Invalid surface nodes")
        self.bore = bore
        self.area_mm2 = math.pi * bore * bore
        self.sectors = sectors
        angular = np.arange(sectors) * math.tau / sectors
        # Two sub-sector midpoints with equal areas per radial interval.
        disk = (angular[:, None] + np.array([-0.25, 0.25]) * math.tau / sectors).ravel()
        rs = bore * np.sqrt((np.arange(rings) + 0.5) / rings)
        unit = np.stack((np.cos(disk), np.sin(disk)), axis=1)
        samples = (unit[:, None, :] * rs[None, :, None]).reshape(-1, 2)
        ix, w, _ = _project(points, faces, samples)
        self.weights = np.zeros((sectors, len(points)))
        sector = np.repeat(np.arange(sectors), 2 * rings)
        np.add.at(self.weights, (sector[:, None], ix), w / (2 * rings))
        self.fraction = np.clip(self.weights.sum(axis=1), 0.0, 1.0)
        self.fraction[self.fraction > 1.0 - 1e-12] = 1.0
        # Include both edges of the rim, not just the centre line.
        unit = np.stack((np.cos(angular), np.sin(angular)), axis=1)
        rim = (unit[:, None, :] * np.linspace(bore, outer, lip)[None, :, None]).reshape(
            -1, 2
        )
        self.ids, self.interp, z = _project(points, faces, rim)
        self.z = z.reshape(sectors, lip)
        if not np.isfinite(self.z).any():
            raise ValueError("No material under the lip")

    def follow(self, down):
        return MovingLip(self, np.asarray(down, float))


class MovingLip:
    """Gap over each sector as a function of one spring coordinate."""

    def __init__(self, surface, down):
        self.surface = surface
        self.load_shape = surface.weights @ down
        self.zero = float(surface.z.max())
        self.relief = self.zero - surface.z
        self.slope = (
            (down[surface.ids] * surface.interp).sum(axis=1).reshape(self.relief.shape)
        )
        if not (
            np.isfinite(down).all()
            and np.all(self.slope[np.isfinite(self.relief)] > 0.0)
        ):
            raise ValueError("Rim points must move in the same normal direction")
        self.slope[~np.isfinite(self.relief)] = 1.0

    def gap(self, offset_mm, x):
        return float(np.min(self.relief + offset_mm + self.slope * x))

    def limit(self, offset_mm):
        bound = (-self.relief - offset_mm) / self.slope
        idx = int(np.argmax(bound))
        return float(bound.flat[idx]), float(self.slope.flat[idx])

    def state(self, offset_mm, x):
        # Approximate the entrance by the minimum annular slit in each sector.
        # Area 2 pi r gap is normalized by pi r^2. Missing surface stays open.
        gap = (self.relief + offset_mm + self.slope * x).min(axis=1)
        blocked = np.clip(1.0 - 2 * gap / self.surface.bore, 0.0, 1.0)
        covered = float(blocked @ self.surface.fraction)
        if not covered:
            return 1.0, 0.0
        opened = 1.0 - covered / self.surface.sectors
        if opened < 1.0e-12:
            opened = 0.0
        # Project the upward force onto the displacement mode.
        return opened, float(blocked @ self.load_shape) / covered


def quads(index):
    panels = np.stack(
        (index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]), axis=2
    ).reshape(-1, 4)
    return np.concatenate((panels[:, [0, 1, 2]], panels[:, [0, 2, 3]]))


def upper_faces(tissue):
    if tissue.name == "ligament":
        nodes = np.arange(len(tissue.rest)).reshape(2, 21, 22)[1]
    else:
        n, m, step = {
            "nerve": (25, 10, 11),
            "dura": (22, 24, 24),
            "muscle": (20, 14, 15),
        }[tissue.name]
        nodes = np.arange(n * step).reshape(n, step)[:, : m // 2 + 1]
    # Offsets are relative to first touch. A uniform contact radius cancels.
    if np.ptp(tissue.props[:, 1]) > 0:
        raise ValueError("Non-uniform contact radii")
    return quads(nodes)


def above(tissue, *, sectors=64, rings=12, lip=5):
    from .current import BORE, OUTER

    return Aperture(
        tissue.rest,
        upper_faces(tissue),
        BORE,
        OUTER,
        sectors=sectors,
        rings=rings,
        lip=lip,
    )
