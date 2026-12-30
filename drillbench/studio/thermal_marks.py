"""Hidden spatial measurements. No sensor position is passed to a policy."""

import numpy as np
from .thermometry import Tissue


def contact_areas(g, contact, electrode, free):
    """Report the heated area and the subset facing open liquid on this grid."""
    q = g.load(contact, electrode, free)
    upper = q.cover[:, :, g.pad :]
    h2 = g.box.pitch**2
    return dict(
        disc_mm2=float(h2 * upper.sum()),
        wet_mm2=float(h2 * np.sum(upper[:, :, :-1] * free[:, :, 1:])),
        tissue_fraction=float(q.tissue.sum()),
        nerve_fraction=float(q.tissue[g.labels == Tissue.NERVE].sum()),
        wall_fraction=float(q.tissue[g.labels == Tissue.VESSEL].sum()),
    )


class RimGauge:
    """Depth of contiguous Ω ≥ 1 below the two cut rims, weighted by arc length."""

    def __init__(self, g):
        self.g = g
        self.voxels = []
        self.weights = []
        self.section = []
        for rim, w in zip(g.ring.indices, g.ring.weights, strict=True):
            a = rim[w > 0] + [0, 0, g.pad]
            self.voxels.append(a)
            self.weights.append(w[w > 0])
            i, j, k = a.T
            depth = k[:, None] - np.arange(k.max() + 1)
            cells = (i[:, None], j[:, None], np.maximum(0, depth))
            solid = (depth >= 0) & (g.labels[cells] >= int(Tissue.VESSEL))
            if not np.all(solid[:, 0]):
                raise ValueError("Unassigned vascular surface")
            self.section.append((cells, solid))
        # A fixed geometric proxy. Choose the first available fat voxel
        # above the nerve closest in XY to the first end, before heating.
        x, y, _ = g.box.xyz
        possible = (g.labels[:, :, 1:] == Tissue.FAT) & (
            g.labels[:, :, :-1] == Tissue.NERVE
        )
        xyz = np.argwhere(possible)
        if not len(xyz):
            raise ValueError("No epidural comparison site")
        xy = np.average(self.voxels[0][:, :2], axis=0, weights=self.weights[0])
        i, j, k = xyz[np.square(xyz[:, :2] - xy).sum(axis=1).argmin()]
        self.sensor = (int(i), int(j), int(k + 1))
        self.position_mm = (float(x[i, 0, 0]), float(y[0, j, 0]), float(g.z[k + 1]))

    def rise(self, temperature):
        t = float(temperature[self.sensor])
        if not np.isfinite(t):
            raise FloatingPointError("Invalid comparison temperature")
        return t - 37.0

    def front(self, omega):
        """Count whole cells down to the first cold cell or loss of continuity."""
        if omega.shape != self.g.labels.shape:
            raise ValueError("Expected the registered thermal domain")
        result = []
        for w, (cells, solid) in zip(self.weights, self.section, strict=True):
            u = omega[cells]
            if not np.isfinite(u[solid]).all():
                raise FloatingPointError("Invalid thermal integral on the section")
            n = np.logical_and.accumulate((u >= 1.0) & solid, axis=1).sum(axis=1)
            result.append(float(w @ n * self.g.box.pitch))
        return tuple(result)
