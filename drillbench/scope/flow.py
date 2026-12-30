"""One-way reduced-order suspended material transport, in phantom mm and s.

Dust parcels are tied to removed cells. The virtual dye port is an experimental
fixture, not a segmented vessel. The fluid velocity is prescribed, not CFD.
"""

import cv2 as cv
import numpy as np

from ..coupled.sim import START
from ..spine.anatomy import STEP, VOL
from .optics import FOCAL, SIZE, project

# This fixed cell can open an artificial red-dye inlet in the workpiece.
SITE = np.array([-17 / 3, -8.0, 24.0])
CENTER = START[:2]
LIMIT = STEP * 0.45
MOUTH_Z = 36.4


class Surface:
    """Only move vertices belonging to the freshly cut triangles."""

    def __init__(self):
        self.maximum = 0.0
        self.moved = 0

    def __call__(self, v, f, cut):
        self.maximum = 0.0
        self.moved = 0
        if not cut.any():
            return v
        mask = np.zeros(len(v), bool)
        mask[f[cut]] = True
        edges = f[mask[f].any(1)]
        left = edges.ravel()
        right = edges[:, [1, 2, 0]].ravel()
        ids = np.flatnonzero(mask)
        degrees = np.bincount(left, minlength=len(v))[ids, None]
        p = v.copy()
        for a in (0.55, -0.21, 0.55, 0.35):
            means = (
                np.stack(
                    [np.bincount(left, p[right, j], minlength=len(v))[ids] for j in range(3)], 1
                )
                / degrees
            )
            p[ids] += a * (means - p[ids])
        delta = p[ids] - v[ids]
        dist = np.linalg.norm(delta, axis=1)
        p[ids] = v[ids] + delta * np.minimum(1.0, LIMIT / np.maximum(dist, 1e-10))[:, None]
        self.maximum = float(np.linalg.norm(p[ids] - v[ids], axis=1).max())
        self.moved = int((dist > 1.0e-6).sum())
        return p


class Transport:
    def __init__(self, seed=7, dye=True, *, center=CENTER):
        self.center = np.asarray(center, dtype=float).copy()
        self.rng = np.random.default_rng(seed)
        self.gas = np.random.default_rng(seed + 1000)
        self.t = 0.0
        self.enabled = dye
        self.opened = None
        self.issued = np.zeros(2)
        self.out = np.zeros(2)
        # x,y,z, velocity noise x,y,z, age, current weight, species, radius
        self.parcels = np.empty((0, 10))
        self.bubbles = np.empty((0, 4))

    def _emit(self, xyz, mass, kind):
        n = len(xyz)
        if n == 0:
            return
        p = np.zeros((n, 10))
        p[:, :3] = xyz
        p[:, 3:6] = self.rng.normal(0, 1, (n, 3))
        p[:, 7] = mass / n
        p[:, 8] = kind
        p[:, 9] = self.rng.uniform(0.6, 1.4, n)
        self.parcels = np.vstack([self.parcels, p])
        self.issued[kind] += mass

    def step(self, now, removed, rotor, wash):
        dt = now - self.t
        if not (0.0 < dt <= 0.021 and wash >= 0 and 0 <= rotor <= 1):
            raise ValueError("Bad transport step")
        self.t = now
        # Existing particles advect over the completed interval only.
        p = self.parcels
        q = p[:, :3]
        inside = np.clip((MOUTH_Z + 0.2 - q[:, 2]) / 0.9, 0, 1)
        x, y = (q[:, :2] - self.center).T.copy()
        u = p[:, 3:6]
        a = np.exp(-dt * 6)
        u[:] = u * a + np.sqrt(1 - a * a) * self.rng.normal(0, 1, u.shape)
        # Along the cutter then across the exposed surface. Swirl weakens away from the axis.
        spin = rotor * 15 / (1.0 + 0.6 * (x * x + y * y))
        stream = 1.0 - inside
        q[:, 0] += dt * (
            stream * (-3.6 - 12.0 * wash + u[:, 0] * 4.1 + 2.2 * np.sin(q[:, 1] * 2.0 + now * 9.0))
            - spin * y
        )
        q[:, 1] += dt * (
            stream * (1.4 + 5.8 * wash + u[:, 1] * 4.2 + 1.8 * np.sin(1.8 * q[:, 0] + now * 6.0))
            + spin * x
        )
        q[:, 2] += dt * (
            inside * (17.0 + 9.0 * rotor + 5.0 * wash) + stream * (3.5 + 2.7 * wash) + u[:, 2] * 2.3
        )
        # Reduced flute passage, restricting lateral motion inside the bore.
        radial = q[:, :2] - self.center
        rad = np.linalg.norm(radial, axis=1)
        corrected = np.clip(rad, 1.11, 1.54)
        q[:, :2] += radial * (inside * (corrected / np.maximum(0.0001, rad) - 1.0))[:, None]
        p[:, 6] += dt
        kind = p[:, 8].astype(int)
        alive = (p[:, 6] < 2.6) & (q[:, 2] < 48.0) & (rad < 13.0)
        drained = p[:, 7] * np.exp(-dt * stream * (1.15 + 3.8 * wash))
        drained[~alive] = 0.0
        self.out += np.bincount(kind, weights=p[:, 7] - drained, minlength=2)
        p[:, 7] = drained
        self.parcels = p[alive]
        if self.opened is not None:
            # A finite decaying pulse from the already uncovered dye port.
            mass = (
                17.0
                * 0.45
                * (np.exp(-(now - dt - self.opened) / 0.45) - np.exp(-(now - self.opened) / 0.45))
            )
            if mass > 1.0e-5:
                self._emit(SITE + self.rng.normal(0, 0.075, (12, 3)), mass, 1)
        if len(removed):
            self._emit(removed, len(removed) * VOL, 0)
            if (
                self.enabled
                and self.opened is None
                and np.any(np.all(abs(removed - SITE) < 1.0e-5, axis=1))
            ):
                self.opened = now
        # Entrained gas bubbles follow the irrigation cross-flow and rise.
        b = self.bubbles
        b[:, :3] += dt * np.array([-6.0 - 13.0 * wash, 4.8 + 3.0 * wash, 3.9])
        self.bubbles = b[(b[:, 0] > -14) & (b[:, 2] < 46.0)]
        n = self.gas.poisson(dt * (1.65 + 15 * wash))
        if n:
            b = np.column_stack(
                [
                    self.gas.uniform(0, 1.2, n),
                    self.gas.uniform(-14.0, -8.0, n),
                    self.gas.uniform(37.5, 40, n),
                    self.gas.uniform(0.038, 0.18, n),
                ]
            )
            self.bubbles = np.vstack((self.bubbles, b))

    def mass(self):
        p = self.parcels
        return np.bincount(p[:, 8].astype(int), weights=p[:, 7], minlength=2)

    def optical_depth(self, depth):
        # Rasterize parcels in front of opaque geometry. Depth slabs occlude
        # the blurred footprint as well as each particle centre.
        s = SIZE // 4
        low = cv.resize(depth, (s, s), interpolation=cv.INTER_NEAREST)
        accum = np.zeros((s, s, 2), "f")
        if not len(self.parcels):
            return cv.resize(accum, (SIZE, SIZE))
        p = self.parcels
        uv, z = project(p[:, :3])
        x, y = np.floor(uv / 4).astype(int).T
        on = (x >= 0) & (y >= 0) & (x < s) & (y < s) & (z > 1.0)
        valid = np.where(on)[0]
        valid = valid[z[valid] < low[y[valid], x[valid]] + 0.04]
        # Convert volume to line-integrated density in camera space.
        for lo, hi in ((0.0, 18.0), (18.0, 21.0), (21.0, 24.0), (24.0, 27.0), (27.0, 150.0)):
            j = valid[(z[valid] >= lo) & (z[valid] < hi)]
            if not len(j):
                continue
            a = p[j]
            sigma = (0.08 + 0.36 * a[:, 6]) * a[:, 9] * FOCAL / (4.0 * z[j])
            for small, big, spread in ((0, 4, 1.8), (4, 9, 5.0), (9, 1e4, 10.0)):
                band = np.where((sigma >= small) & (sigma < big))[0]
                if not len(band):
                    continue
                ix = j[band]
                weights = p[ix, 7] * (FOCAL / (z[ix] * 4)) ** 2
                index = (y[ix] * s + x[ix]) * 2 + p[ix, 8].astype(int)
                buf = (
                    np.bincount(index, weights=weights, minlength=s * s * 2)
                    .reshape(s, s, 2)
                    .astype("f")
                )
                image = cv.GaussianBlur(buf, (0, 0), spread, borderType=cv.BORDER_CONSTANT)
                accum += image * np.clip((low - lo) / 2.5, 0, 1)[:, :, None]
        accum *= np.float32([1.38, 6.8])
        return cv.resize(accum, (SIZE, SIZE))

    def bubble_image(self, rgb, depth):
        count = 0
        uv, z = project(self.bubbles[:, :3])
        for (x, y), distance, r in zip(uv, z, self.bubbles[:, 3]):
            if distance <= 0:
                continue
            radius = FOCAL * r / distance
            i, j = int(round(x)), int(round(y))
            h = int(radius + 2)
            if min(i, j, SIZE - i, SIZE - j) <= h or depth[j, i] <= distance:
                continue
            count += 1
            dy, dx = np.mgrid[-h : h + 1, -h : h + 1].astype("f")
            rr = np.hypot(dx, dy) / radius
            fresnel = 0.67 * np.exp(-(((rr - 0.9) / 0.13) ** 2))
            shine = np.exp(-((dx / radius + 0.38) ** 2 + (dy / radius + 0.58) ** 2) * 26.0)
            patch = rgb[j - h : j + h + 1, i - h : i + h + 1]
            refracted = cv.remap(patch, h + dx * 0.73, h + dy * 0.73, cv.INTER_LINEAR)
            shade = refracted * (1.0 - 0.55 * fresnel[:, :, None]) + shine[:, :, None] * 0.92
            weight = np.clip((1.08 - rr) * 8.0, 0, 1)[:, :, None]
            patch += weight * (shade - patch)
        self.visible_bubbles = count


def fluid(rgb, depth, flow):
    density = flow.optical_depth(depth)
    dust, blood = cv.split(density)
    total = dust + blood
    tr = np.exp(-total)
    fraction = blood / np.maximum(total, 1.0e-6)
    # Extinction and in-scattering; red dye absorbs green and blue more strongly.
    milky = np.float32([0.91, 0.815, 0.695])
    dye = np.float32([0.69, 0.037, 0.024])
    shade = milky + fraction[:, :, None] * (dye - milky)
    blurred = cv.GaussianBlur(rgb, (0, 0), 4.0)
    mixed = rgb * tr[:, :, None] + (1 - tr)[:, :, None] * (0.14 * blurred + 0.86 * shade)
    flow.bubble_image(mixed, depth)
    return mixed, tr, density
