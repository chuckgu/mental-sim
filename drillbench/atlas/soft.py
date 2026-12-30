"""Local, synthetic, overdamped 3-D spring lattice in millimetres."""

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.spatial import cKDTree

from ..spine.anatomy import mesh
from ..transfer.scene import part
from .scans import ZERO

STEP = 0.65
TYPES = (71, 63, 50, 53)


class Tissue:
    def __init__(self, b):
        a = np.arange(-10, 11) * STEP
        h = np.arange(11, 41.1, STEP)
        self.axes = (a - 5, a - 8, h)
        x, y, z = np.meshgrid(a, a, h, indexing="ij")
        self.grid = np.stack([x - 5, y - 8, z], axis=-1)
        d = b.bottom - z
        labels = np.zeros(z.shape, "u1")
        # These local surrogates are placed relative to the lower face, not
        # segmented or tracked patient tissue. Carve out all labelled bone.
        labels[(x / 5.6) ** 2 + (y / 5.3) ** 2 + ((d - 1.15) / 0.94) ** 2 < 1] = 63
        labels[((x - 1.0) / 4.2) ** 2 + (y / 6) ** 2 + ((d - 3.95) / 1.95) ** 2 < 1] = 50
        labels[((x + 1.9 - y * 0.13) / 0.95) ** 2 + ((d - 3.2 + 0.08 * y) / 0.83) ** 2 < 1] = 53
        labels[((abs(x) - 4.5) / 2.55) ** 2 + (y / 6.0) ** 2 + ((z - 36.25) / 2.1) ** 2 < 1] = 71
        p = np.moveaxis(self.grid + ZERO, -1, 0)
        volume = ndi.map_coordinates((b.labels > 0).astype("f"), p, order=1)
        labels[volume > 0.32] = 0
        self.ids = labels[labels > 0]
        self.rest = self.grid[labels > 0]
        self.ix = np.column_stack(np.nonzero(labels))
        self.active = np.ones(len(self.ids), bool)
        self.u = np.zeros_like(self.rest)
        self.base = np.choose(np.searchsorted([50, 53, 63, 71], self.ids), [0.14, 0.09, 0.22, 0.10])
        tree = cKDTree(self.rest)
        self.i, self.j = tree.query_pairs(STEP * 1.76, output_type="ndarray").T
        self.force = np.zeros(3)
        self.peak = np.zeros(3)
        self.peak_load = 0.0
        self.rebuild()

    def rebuild(self):
        i, j = self.i, self.j
        ok = self.active[i] & self.active[j]
        i, j = i[ok], j[ok]
        distance = np.linalg.norm(self.rest[i] - self.rest[j], axis=1)
        weight = np.where(self.ids[i] == self.ids[j], 1.0, 0.45) * STEP / distance
        n = len(self.rest)
        W = sparse.csr_matrix((np.r_[weight, weight], (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        degree = np.asarray(W.sum(1)).ravel()
        self.L = sparse.diags(1 / np.maximum(degree, 1)) @ (W - sparse.diags(degree))
        self.surfaces = []
        for tag in TYPES:
            ids = np.flatnonzero((self.ids == tag) & self.active)
            if not len(ids):
                continue
            field = np.zeros(self.grid.shape[:3], "f")
            field[tuple(self.ix[ids].T)] = 1
            axes = [np.r_[a[0] - STEP, a, a[-1] + STEP] for a in self.axes]
            v, f = mesh(np.pad(field, 1), axes)
            dist, idx = cKDTree(self.rest[ids]).query(v, k=min(4, len(ids)))
            if len(ids) == 1:
                dist, idx = dist[:, None], idx[:, None]
            w = 1.0 / np.maximum(dist, 0.05) ** 2
            self.surfaces.append((tag, v, f, ids[idx], w / w.sum(1, keepdims=True)))
        self.maps = {k: (self.ids == k) & self.active for k in TYPES}

    def step(self, tip, radius, blade):
        delta = self.rest + self.u - tip
        if blade:
            # A small box defines the swept knife footprint. Erase only
            # muscle/ligament cells and remove every incident spring.
            cut = (self.maps[71] | self.maps[63]) & (np.abs(delta) < [0.32, 0.87, 0.81]).all(1)
            if cut.any():
                self.active[cut] = False
                self.u[cut] = 0
                self.rebuild()
        r = np.linalg.norm(delta, axis=1)
        penetration = np.maximum(0.0, radius + 0.32 - r) * self.active
        displacement = delta * (penetration / np.maximum(1e-6, r))[:, None]
        loads = displacement * self.base[:, None]
        self.force = -loads.sum(0)
        self.protected = float(np.linalg.norm(loads[self.maps[50] | self.maps[53]], axis=1).sum())
        self.peak_load = max(self.peak_load, self.protected)
        # One 10 ms relaxation step. Inter-layer edges propagate vector motion.
        self.u += 0.30 * (self.L @ self.u) - 0.045 * self.u + 0.45 * displacement
        self.peak = np.maximum(self.peak, np.abs(self.u).max(axis=0))

    def meshes(self):
        for tag, v, f, idx, wt in self.surfaces:
            yield part(v + np.einsum("ij,ijk->ik", wt, self.u[idx]), f, tag)

    def motion(self, tag):
        return float(np.linalg.norm(self.u[self.maps[tag]], axis=1).max(initial=0))
