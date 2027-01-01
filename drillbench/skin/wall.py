"""Subcell thermometry on the centre surface of a tubular wall.

Sampling sites are set by the input polylines, never by occupied cells.
Interpolate temperatures before integrating the rate, not the converse.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..engine import wp
from .materials import WALL

wp.set_module_options({"enable_backward": False})

DIRECTIONS = 16


@dataclass(frozen=True)
class WallSamples:
    """Visible portions of geometric rings. Not a prediction of vessel closure.

    segment and arc_mm label each ring. Columns run around its tangent,
    starting on the superficial side. Masked/outside locations have NaN
    for the three sampled fields. by_direction is the fraction over one
    along a segment, separately per direction. fraction_over_one pools
    the valid samples on the segment.
    """

    segment: np.ndarray
    arc_mm: np.ndarray
    xyz_mm: np.ndarray
    temperature_c: np.ndarray
    peak_c: np.ndarray
    omega: np.ndarray
    by_direction: np.ndarray
    fraction_over_one: np.ndarray


def _rings(patch):
    seg, along, rings = [], [], []
    phi = np.arange(DIRECTIONS) * (2 * math.pi / DIRECTIONS)
    real = []
    for i, (j, a, b) in enumerate(patch.segments):
        tube = patch.vessels[j]
        n = max(1, math.ceil((b - a) / 0.1 - 1e-9))
        arc = a + (b - a) * (np.arange(n) + 0.5) / n
        steps = tube.steps_mm
        knots = np.r_[0.0, np.cumsum(steps)]
        k = np.minimum(len(steps) - 1, np.searchsorted(knots, arc, side="right") - 1)
        pts = np.asarray(tube.points_mm, float)
        u = (pts[k + 1] - pts[k]) / steps[k, None]
        centre = pts[k] + (arc - knots[k])[:, None] * u
        face = u * u[:, 2:3] - [0, 0, 1]
        face[np.linalg.norm(face, axis=1) < 1e-10] = [1.0, 0.0, 0.0]
        face /= np.linalg.norm(face, axis=1)[:, None]
        side = np.cross(u, face)
        radius = 0.5 * (tube.diameter_mm + tube.wall_mm)
        rings.append(
            centre[:, None, :]
            + radius
            * (
                face[:, None, :] * np.cos(phi)[:, None]
                + side[:, None, :] * np.sin(phi)[:, None]
            )
        )
        real.extend([tube.wall_mm > 0] * n)
        seg.extend([i] * n)
        along.extend(arc)
    seg, along, rings = np.asarray(seg), np.asarray(along), np.concatenate(rings)
    dims = np.array(patch.labels.shape[::-1]) * [patch.xy, patch.xy, patch.dz]
    valid = np.all(
        (rings >= -dims * [0.5, 0.5, 0.0]) & (rings <= dims * [0.5, 0.5, 1.0]), axis=2
    )
    valid &= np.array(real)[:, None]
    # No wall inside another branch's lumen. Do this geometrically so
    # that the exclusion itself cannot change with the voxel pitch.
    for tube in patch.vessels:
        radius2 = (tube.diameter_mm / 2) ** 2
        path = np.asarray(tube.points_mm, float)
        for start, end in zip(path, path[1:]):
            v = end - start
            d = rings - start
            t = np.clip((d @ v) / (v @ v), 0.0, 1.0)
            valid &= np.sum((d - t[..., None] * v) ** 2, axis=2) > radius2 + 1e-14
    return seg, along, rings, valid


def stencil(axes, xyz, device):
    """Trilinear weights on cell centres, constant to the exterior face."""
    coords = xyz.reshape(-1, 3)
    ids = np.zeros((len(coords), 8), np.int32)
    weights = np.ones_like(ids, float)
    for axis, centres in enumerate(axes):
        x = coords[:, axis]
        hi = np.searchsorted(centres, x, side="right").clip(0, len(centres) - 1)
        lo = np.maximum(hi - 1, 0)
        width = centres[hi] - centres[lo]
        r = np.divide(
            x - centres[lo], width, out=np.zeros_like(x), where=width > 0
        ).clip(0.0, 1.0)
        right = (np.arange(8) & (1 << axis)) != 0
        step = np.prod([len(c) for c in axes[:axis]], dtype=np.int32)
        ids += step * np.where(right, hi[:, None], lo[:, None]).astype(np.int32)
        weights *= np.where(right, r[:, None], 1.0 - r[:, None])
    return wp.array(ids, dtype=int, device=device), wp.array(
        weights, dtype=float, device=device
    )


def mesh_axes(mesh):
    def axis(n):
        return (np.arange(n) + 0.5 - n / 2) * mesh.pitch_mm

    return (
        axis(mesh.shape[2]),
        axis(mesh.shape[1]),
        np.cumsum(mesh.dz_mm) - 0.5 * mesh.dz_mm,
    )


@wp.kernel
def _advance(
    indices: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    old: wp.array(dtype=float),
    after: wp.array(dtype=float),
    dt: float,
    kelvin: float,
    law: wp.vec2,
    state: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    a = float(0.0)
    b = float(0.0)
    for j in range(8):
        k = indices[i, j]
        w = weights[i, j]
        a += w * old[k]
        b += w * after[k]
    # Midpoint rule on the very same steps as the finite volumes.
    rate = wp.exp(wp.min(65.0, law[0] - law[1] / wp.max(1.0, kelvin + 0.5 * (a + b))))
    t = state[i]
    state[i] = wp.vec4(b, wp.max(t[1], wp.max(a, b)), t[2] + dt * rate, a)


@wp.kernel
def _wall_state(
    indices: wp.array(dtype=int),
    offset: int,
    state: wp.array(dtype=wp.vec4),
    levels: int,
    ntypes: int,
    changed: wp.array(dtype=wp.uint16),
):
    # Retain material identity and any independent optical flags.
    i = wp.tid()
    j = indices[i]
    old = int(changed[j])
    base = old - ((old / ntypes) % levels) * ntypes
    omega = state[offset + i][2]
    level = int((1.0 - wp.exp(-omega)) * float(levels - 1) + 0.5)
    changed[j] = wp.uint16(base + level * ntypes)


class Wall:
    """One persistent integral through all three stages of the thermal solve."""

    def __init__(self, run):
        p = run.patch
        self.segment, self.arc, self.xyz, self.valid = _rings(p)
        self.count = len(p.segments)
        self.initial = run.heat.initial_c
        # Retain the independent geometric rings and also sample the
        # wall voxel centres. Assigning a whole merged cell's dose to its
        # wall voxels biases the legacy volume and subsequent optics.
        k, j, i = np.unravel_index(p.wall_index, p.labels.shape)
        sites = np.vstack(
            (self.xyz.reshape(-1, 3), np.stack((p.x[i], p.y[j], p.z[k]), axis=1))
        )
        self.index = wp.array(p.wall_index, dtype=int, device=run.device)
        self.state = wp.zeros(len(sites), dtype=wp.vec4, device=run.device)
        self.started = False
        self.law = wp.vec2(*WALL.logarithmic)
        self.maps = {}

        def install(h, axes):
            self.maps[id(h)] = stencil(axes, sites, run.device)

        install(run.heat, mesh_axes(run.heat.mesh))
        if run.nest:
            start, span = run.nest.window
            axes = [x[a : a + n] for x, a, n in zip((p.x, p.y, p.z), start, span)]
            install(run.nest.fine, axes)
        if run._coarse:
            h = run._coarse.heat
            install(h, mesh_axes(h.mesh))

    def reset(self):
        self.started = False
        self.state.zero_()

    def advance(self, grid, dt):
        self.started = True
        wp.launch(
            _advance,
            dim=self.state.size,
            inputs=[
                *self.maps[id(grid)],
                grid.next,
                grid.t,
                dt,
                self.initial + 273.15,
                self.law,
                self.state,
            ],
            device=grid.device,
            record_tape=False,
        )

    def colour(self, levels, ntypes, changed):
        if self.started and self.index.size:
            wp.launch(
                _wall_state,
                dim=self.index.size,
                inputs=[
                    self.index,
                    self.valid.size,
                    self.state,
                    levels,
                    ntypes,
                    changed,
                ],
                device=self.state.device,
                record_tape=False,
            )

    def voxel_omega(self):
        if not self.started or not self.index.size:
            return None
        return self.state[self.valid.size :].numpy()[:, 2].astype(float)

    def read(self):
        t = (
            self.state[: self.valid.size]
            .numpy()
            .reshape(*self.valid.shape, 4)
            .astype(float)
        )
        t[~self.valid] = np.nan
        t[:, :, :2] += self.initial
        hits = t[:, :, 2] >= 1

        def counts(mask):
            result = np.zeros((self.count, DIRECTIONS), np.int32)
            np.add.at(result, self.segment, mask)
            return result

        def share(a, b):
            return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)

        num, den = counts(hits), counts(self.valid)
        return WallSamples(
            self.segment.copy(),
            self.arc.copy(),
            self.xyz.copy(),
            t[:, :, 0],
            t[:, :, 1],
            t[:, :, 2],
            share(num, den),
            share(num.sum(axis=1), den.sum(axis=1)),
        )
