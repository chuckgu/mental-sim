"""Bilateral lamina wedge in the milling fixture. All lengths in mm.

The origin is the central point of the outer plane. +x crosses the groove,
+y runs along it, +z points out toward the spindle. Each signed angle specifies
dz/dx or dz/dy by its tangent. Only the new specimen calls this code.
"""

from dataclasses import dataclass
import math

import numpy as np

from .cut import Layer
from .lamina import Lamina, TOP, RADIUS
from .laminar_window import Envelope, TRAVEL_MM
from .milling import CuttingGrid


@dataclass(frozen=True, slots=True, kw_only=True)
class Wedge(Lamina):
    outer_x_deg: float = 0.0
    outer_y_deg: float = 0.0
    inner_x_deg: float = 0.0
    inner_y_deg: float = 0.0

    def __post_init__(self):
        # Inherit material limits, not the flat fixture's 4–8 mm thickness cap.
        Lamina(
            shell=self.shell,
            transition=self.transition,
            fraction=self.fraction,
            net=self.net,
        )
        angles = (
            self.outer_x_deg,
            self.outer_y_deg,
            self.inner_x_deg,
            self.inner_y_deg,
        )
        if not (
            type(self.thickness) in (float, int)
            and 2 * (self.shell + self.transition) < self.thickness <= 24.0
            and all(type(d) in (float, int) and abs(d) < 75.0 for d in angles)
        ):
            raise ValueError("Invalid wedge thickness or angle")
        dx, dy = self.slopes[0] - self.slopes[1]
        if self.thickness <= RADIUS * math.hypot(dx, dy) + 0.5 * TRAVEL_MM * abs(dy):
            raise ValueError("Planes cross in the planned aperture")

    @property
    def slopes(self):
        return np.tan(
            np.deg2rad(
                [
                    [self.outer_x_deg, self.outer_y_deg],
                    [self.inner_x_deg, self.inner_y_deg],
                ]
            )
        )

    @property
    def normals(self):
        """Unit normals of both planes, with positive z."""
        n = np.column_stack((-self.slopes, np.ones(2)))
        return n / np.linalg.norm(n, axis=1)[:, None]

    def heights(self, x, y):
        top, floor = self.slopes
        return top[0] * x + top[1] * y, floor[0] * x + floor[1] * y - self.thickness

    def start_mm(self, case):
        """Begin beyond the sloping upper face, above the first end of the slot."""
        if case.lamina != self:
            raise ValueError("Different specimen")
        y = -case.width / 2
        centre = self.heights(0.0, y)[0] + case.mill().radius / self.normals[0, 2]
        return TOP + np.array([0.0, y, centre + 0.5])

    def stock(self, case, h):
        """Build this sloping stock without importing CT tooling into flat tasks."""
        if case.lamina != self:
            raise ValueError("Different specimen")
        return specimen(case, h)

    def profile(self, x, y):
        return (*self.heights(x, y), *self.normals[:, 2])


@dataclass(frozen=True, slots=True)
class Fit:
    wedge: Wedge
    outer_center_mm: float
    rms_mm: tuple
    peak_mm: tuple


def fit_planes(sheet: Envelope, **material):
    """Least squares on the original round-ended window, not its bounding box."""
    u, v = np.mgrid[-40:41, -70:71] * 0.05
    uv = Envelope(*sheet.at(u, v), 0.05)
    k = uv.window()
    z = np.column_stack([uv.outer[k], uv.inner[k]])
    if not np.all(np.isfinite(z)) or np.any(z[:, 0] <= z[:, 1]):
        raise ValueError("Incomplete or crossed sheet")
    a = np.column_stack([u[k], v[k], np.ones(len(z))])
    coeff = np.linalg.lstsq(a, z, rcond=None)[0]
    outer, inner = coeff[2]
    angles = np.degrees(np.arctan(coeff[:2])).T.tolist()
    err = a @ coeff - z
    return Fit(
        Wedge(
            thickness=float(outer - inner),
            outer_x_deg=angles[0][0],
            outer_y_deg=angles[0][1],
            inner_x_deg=angles[1][0],
            inner_y_deg=angles[1][1],
            **material,
        ),
        float(outer),
        tuple(np.sqrt(np.mean(err**2, axis=0)).tolist()),
        tuple(np.max(abs(err), axis=0).tolist()),
    )


class WedgeGrid(CuttingGrid):
    """Track actual solid columns including partially occupied boundary cells."""

    def _apply(self, ix, fraction, *, crushing=False):
        old = self.wear[ix]
        super()._apply(ix, fraction, crushing=crushing)
        np.add.at(self.remaining_mm, ix[:2], self.h * (old - self.wear[ix]))


def _depth(z, profile):
    top, base, ca, cb = profile[:4]
    return np.minimum((top - z) * ca, (z - base) * cb)


def _foam(sample, mill, pitch, xyz, solid, wear, profile, transform):
    """Integrate inclined shells and the same strut field on CPU subpoints."""
    from .struts import FINE_MM, piece, struts

    cortex = mill.composition.cortex
    share = np.full(solid.shape, cortex)
    # Air and cells wholly in the cortex need no evaluations of the strut net.
    center = xyz[..., 2] - 0.5 * wear * pitch
    depth = _depth(center, profile)
    ix = np.nonzero(solid & (depth > sample.shell - pitch))
    place, swell = piece(sample)
    n = max(2, round(pitch / FINE_MM))
    edge = (np.arange(n) + 0.5) / n - 0.5
    sub = np.stack(np.meshgrid(edge, edge, edge, indexing="ij"), axis=-1).reshape(-1, 3)
    for start in range(0, len(ix[0]), 1024):
        part = tuple(j[start : start + 1024] for j in ix)
        loc = xyz[part].copy()
        loc[:, 2] = center[part]
        local = sub[None, :, :] * pitch
        length = (1 - wear[part])[:, None] * pitch
        points = loc[:, None, :] + local
        points[:, :, 2] = loc[:, 2, None] + sub[:, 2] * length
        # Signed distances along both unit normals. For the measured patch,
        # use the tangent plane in each column.
        dx = points - loc[:, None, :]
        a, b, ca, cb, ga, gb = _profile_at(profile, part)
        surface = np.minimum(
            (a - loc[:, 2, None] + np.sum(ga * dx[:, :, :2], axis=-1) - dx[:, :, 2])
            * ca,
            (loc[:, 2, None] - b + dx[:, :, 2] - np.sum(gb * dx[:, :, :2], axis=-1))
            * cb,
        )
        fade = np.clip((surface - sample.shell) / sample.transition, 0.0, 1.0)
        fade *= fade * (3.0 - 2.0 * fade)
        p = points.reshape(-1, 3)
        if transform is not None:
            p = transform(p)
        gap = struts(p + place, device="cpu").reshape(fade.shape)
        bone = np.clip(0.5 - (gap - swell) / (pitch / n), 0.0, 1.0)
        share[part] = np.mean(cortex + fade * (bone - cortex), axis=1)
    return np.clip(share, 0.0, 1.0)


def _profile_at(profile, part):
    keys = part[:2]
    return (
        *(v[keys] for v in profile[:4]),
        *(v[keys][:, None, :] for v in profile[4:]),
    )


def specimen(case, h=1 / 3, *, profile=None, transform=None):
    """Make a stock usable by Sweep. A profile supplies heights and normal cosines."""
    if not isinstance(case.lamina, Wedge) or not 0.1 <= h <= 0.5:
        raise ValueError("Need a wedge and a supported pitch")
    sample = case.lamina
    if profile is None:
        profile = sample.profile
    nx, ny = math.ceil(4.0 / h), math.ceil(5.0 / h)
    a, b = np.arange(-nx - 2, nx + 3), np.arange(-ny - 2, ny + 3)
    x, y = np.meshgrid(a * h, b * h, indexing="ij")
    top, base, ca, cb = np.broadcast_arrays(*profile(x, y))
    use = (np.abs(a[:, None]) <= nx) & (np.abs(b[None, :]) <= ny)
    use &= np.isfinite(top) & np.isfinite(base) & (top > base)
    if not np.any(use):
        raise ValueError("Empty wedge")
    # The exterior grid halo is air. Clipping a corner never creates an
    # opening since only initially occupied columns are eligible.
    low = math.floor(base[use].min() / h + 1.0e-9) - 2
    high = math.ceil(top[use].max() / h - 1.0e-9) + 3
    z = (np.arange(low, high) + 0.5) * h
    lo = np.maximum(base[..., None], z - 0.5 * h)
    hi = np.minimum(top[..., None], z + 0.5 * h)
    full = np.where(use[..., None], np.clip((hi - lo) / h, 0.0, 1.0), 0.0)
    full[full < 1.0e-10] = 0.0
    full[full > 1.0 - 1.0e-10] = 1.0
    solid = full > 0.0
    # The contact law wears each cell from its upper face. Move only the
    # support of a partial bottom cell so it ends on the actual inner plane.
    wear = np.where(solid, 1.0 - full, 0.0)
    xyz = np.stack(np.meshgrid(a * h, b * h, z, indexing="ij"), axis=-1)
    shift = np.where(solid, lo - (z - h * 0.5), 0.0)
    xyz[..., 2] += np.where(shift > 1.0e-10, shift, 0.0)
    info = tuple(f[..., None] for f in (top, base, ca, cb))
    depth = _depth(xyz[..., 2] - 0.5 * h * wear, info)
    layers = np.where(
        depth < sample.shell,
        Layer.CORTEX,
        np.where(
            depth < sample.shell + sample.transition, Layer.TRANSITION, Layer.TRABECULAR
        ),
    )
    mill = case.mill()
    mineral = None
    if sample.net is not None:
        grad = tuple(
            np.stack(np.gradient(surface, h), axis=-1) for surface in (top, base)
        )
        mineral = _foam(sample, mill, h, xyz, solid, wear, (*info, *grad), transform)
    g = WedgeGrid(
        (a * h + TOP[0], b * h + TOP[1], z + TOP[2]),
        solid.astype("f"),
        layers.astype("u1"),
        mill,
        xyz=xyz + TOP,
        mineral=mineral,
    )
    g.wear[:] = wear
    g.field[:] = full
    g.remaining_mm = full.sum(axis=2) * h
    g.initial_mm = g.remaining_mm.copy()
    return g
