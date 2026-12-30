"""One surface for pressure, contact and the inspection camera.

The blood and veil coordinate transforms assume a centred liquid box.
Keep that convention while giving the deepest specimen room to deform.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..transfer.scene import part
from .current import BORE, OUTER, Chamber
from .embed import Phantom, TAGS, MUSCLE, HALF, rim
from .flexion import Body
from .lamina import TOP
from .mouth_patch import Aperture


class Deep(Chamber):
    @cached_property
    def shape(self):
        x, y, n = super().shape
        return x, y, n + 2 * round(4 / (3 * self.pitch))


def envelope(points, faces, x, y):
    """Highest intersection at each Cartesian ray. Ignore edge-on faces."""
    out = np.full((len(x), len(y)), -np.inf)
    tri = points[faces]
    low, high = tri.min(axis=1), tri.max(axis=1)
    i0 = np.searchsorted(x, low[:, 0] - 1.0e-12)
    j0 = np.searchsorted(y, low[:, 1] - 1.0e-12)
    ni = np.searchsorted(x, high[:, 0] + 1.0e-12, "right") - i0
    nj = np.searchsorted(y, high[:, 1] + 1.0e-12, "right") - j0
    count = ni * nj
    ids = np.repeat(np.arange(len(count)), count)
    if not ids.size:
        return out
    local = np.arange(len(ids)) - np.repeat(np.cumsum(count) - count, count)
    i, j = i0[ids] + local // nj[ids], j0[ids] + local % nj[ids]
    a, b, c = tri[ids].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    good = np.abs(det) > 1e-12
    det[~good] = 1.0
    dx, dy = x[i] - a[:, 0], y[j] - a[:, 1]
    r = (dx * v[:, 1] - dy * v[:, 0]) / det
    s = (dy * u[:, 0] - dx * u[:, 1]) / det
    good &= (r >= -1e-12) & (s >= -1e-12) & (r + s <= 1.0 + 1.0e-12)
    z = a[:, 2] + r * u[:, 2] + s * v[:, 2]
    np.maximum.at(out, (i[good], j[good]), z[good])
    return out


@dataclass(frozen=True, slots=True)
class Influence:
    """Part of a line's obstruction carried by the moving tissue."""

    open_fraction: float
    weights: np.ndarray

    def load(self, seal_mn, hydraulic_open):
        if not (
            0.0 <= hydraulic_open <= self.open_fraction + 1.0e-12
            and 0.0 <= seal_mn < np.inf
        ):
            raise ValueError("Inconsistent obstruction")
        q = np.zeros((len(self.weights), 3))
        if hydraulic_open < 1.0 and seal_mn:
            # Any additional area occluded on the MAC grid is not attributed
            # to this surface. The resultant on tissue is at most seal_mn.
            q[:, 2] = self.weights * (0.001 * seal_mn / (1.0 - hydraulic_open))
        return q


class Window:
    def __init__(self, thickness_mm, below, **settings):
        self.frame = Phantom(thickness_mm, below)
        self.floor_mm = self.frame.floor_mm
        self.body = Body(below, self.floor_mm, **settings)
        self._rim = self.frame.parts()[0]
        self._clear = Influence(1.0, np.zeros(len(self.body.rest)))

    def masks(self, box, points=None):
        p = self.body.x if points is None else points
        x, y, z = box.xyz
        h = envelope(p, self.body.skin.faces, x.ravel(), y.ravel())
        side = (abs(x) >= HALF[0] - 1) | (abs(y) >= HALF[1] - 1)
        solid = (z < rim(x, y)) & side | (z < h[:, :, None] + 1.0e-6)
        room = (z < -self.frame.thickness_mm) & ~solid & (z > box.lower[2])
        return solid, room

    def cells(self, box):
        return self.masks(box)[0]

    def space(self, box):
        return self.masks(box)[1]

    def parts(self, box=None, points=None):
        b = self.body
        base = (box or Deep()).lower[2]
        bed = np.array([[-3, -4, base], [3, -4, base], [3, 4, base], [-3, 4, base]])
        # The closing plane represents only the bottom of the liquid box.
        return [
            self._rim,
            part(bed + TOP, np.array([[0, 1, 2], [0, 2, 3]]), MUSCLE),
            part((b.x if points is None else points) + TOP, b.skin.faces, TAGS[b.name]),
        ]

    def influence(self, mouth, points=None):
        """A vertical load integrated over the actual disk under the lip."""
        b = self.body
        points = b.x if points is None else points
        if mouth is None or mouth[2] - points[b.skin.nodes, 2].max() >= BORE / 2:
            return self._clear
        p = points - np.asarray(mouth)
        f = b.skin.faces
        xy = p[f, :2]
        near = (xy.min(axis=1) <= OUTER).all(axis=1) & (xy.max(axis=1) >= -OUTER).all(
            axis=1
        )
        if not near.any():
            return self._clear
        try:
            disk = Aperture(p, f[near], BORE, OUTER)
        except ValueError as e:
            if str(e) == "No material under the lip":
                return self._clear
            raise
        gap = -disk.z.max(axis=1)
        blocked = np.clip(1.0 - 2.0 * gap / BORE, 0.0, 1.0)
        weights = (blocked @ disk.weights) / disk.sectors
        # At clamped material the corresponding weight goes to its support.
        opened = float(1.0 - np.clip(weights.sum(), 0.0, 1.0))
        weights[b.solid.fixed] = 0.0
        return Influence(opened, weights)
