"""Passive time-resolved cross sections, sampled on the existing thermal clock."""

from dataclasses import dataclass
import math
import weakref
import numpy as np

from ..engine import wp
from .heat import Rates, _damage_rate
from .refill import Components, past, slot
from .region import combined

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _sample(
    cells: wp.array(dtype=wp.vec4i),  # parent, local, late, optical material
    kinds: wp.array(dtype=int),
    old: wp.array(dtype=float),
    new_t: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    inner_old: wp.array(dtype=float),
    inner_t: wp.array(dtype=float),
    inner_history: wp.array(dtype=wp.vec4),
    parent_history: wp.array(dtype=wp.vec4),
    sites: wp.array(dtype=wp.vec2i),  # wall probe, optical voxel
    parts: Components,
    wall: wp.array(dtype=wp.vec4),
    active: int,  # 1 = local mesh live, 2 = late mesh live
    law: Rates,
    offset: float,
    dt: float,
    fraction: float,
    frame: int,
    result: wp.array2d(dtype=wp.vec3),
):
    i = wp.tid()
    site = cells[i]
    parent = site[0]
    sub = site[1]
    j = wp.where(active == 2, site[2], parent)
    a = old[j]
    b = new_t[j]
    h = history[j]
    if active == 2:
        # The late-grid accumulator only contains this interval's increment.
        h = combined(parent_history[parent], h)
    part = slot(parts, parent, sites[i][1])
    if part >= 0:
        h = past(parts, part, h)
        if parts.pending == 0:
            a = parts.t[part]
            b = a
    if sub >= 0:
        if active == 1:
            a = inner_old[sub]
            b = inner_t[sub]
            h = inner_history[sub]
        else:
            h = combined(h, inner_history[sub])
    k = kinds[site[3]]
    dose = float(0.0)
    if k >= 0:
        # Interpolate *within the existing step*. Its entire integral used
        # the midpoint temperature. No extra steps or history updates.
        dose = h[k]
        if sites[i][0] >= 0:
            probe = wall[sites[i][0]]
            a = wp.where(dt == 0.0, probe[0], probe[3])
            b = probe[0]
            dose = probe[2]
        if fraction < 1.0:
            kelvin = wp.max(1.0, offset + 273.15 + 0.5 * (a + b))
            if k == 2:
                dose -= (
                    (1.0 - fraction)
                    * dt
                    * _damage_rate(kelvin, law.first, law.power[0])
                )
            else:
                dose -= (
                    (1.0 - fraction)
                    * dt
                    * _damage_rate(kelvin, law.second, law.power[1])
                )
    result[frame, i] = wp.vec3(
        offset + wp.lerp(a, b, fraction), wp.max(0.0, dose), offset + h[1]
    )


def _sites(run, points):
    patch = run.patch
    nz, ny, nx = patch.labels.shape
    # Coordinates on a voxel face use the deeper or positive-side cell.
    ix = np.floor(points[:, 0] / patch.xy + nx / 2).astype(int).clip(0, nx - 1)
    iy = np.floor(points[:, 1] / patch.xy + ny / 2).astype(int).clip(0, ny - 1)
    iz = np.arange(nz)[:, None]
    z = np.repeat(np.arange(len(run.counts)), run.counts)[:, None]
    y, x = iy // run.factor, ix // run.factor
    _, h, w = run.heat.mesh.shape
    parent = (z * h + y) * w + x
    sub = np.full(parent.shape, -1)
    if run.nest:
        (x0, y0, z0), (sx, sy, sz) = run.nest.window
        a, b, c = ix - x0, iy - y0, iz - z0
        ok = (a >= 0) & (a < sx) & (b >= 0) & (b < sy) & (c >= 0) & (c < sz)
        near = np.pad(run.nest.near, 1)
        at = [
            (q - first + 1).clip(0, n - 1)
            for q, first, n in zip((z, y, x), run.nest.offset, near.shape)
        ]
        ok &= near[tuple(at)]
        sub[ok] = ((c * sy + b) * sx + a)[ok]
    late = parent
    if run._coarse:
        s = run._coarse.factor
        v = run._coarse.parent.numpy()[z]
        late = (v * (h // s) + y // s) * (w // s) + x // s
    cells = (
        np.stack([parent, sub, late, patch.labels[iz, iy, ix]], axis=-1)
        .astype(np.int32)
        .reshape(-1, 4)
    )
    wall = np.full(len(cells), -1, np.int32)
    locs = ((iz * ny + iy) * nx + ix).ravel()
    if run.heat.wall is not None and len(patch.wall_index):
        row = np.searchsorted(patch.wall_index, locs).clip(0, len(patch.wall_index) - 1)
        keep = patch.wall_index[row] == locs
        wall[keep] = row[keep] + run.heat.wall.valid.size
    return cells, np.column_stack((wall, locs)).astype(np.int32)


@dataclass(frozen=True)
class Cut:
    """A passive snapshot. The fields have axes [depth, point along line]."""

    xy_mm: np.ndarray
    z_mm: np.ndarray
    temperature_c: np.ndarray
    omega: np.ndarray
    coldest_c: np.ndarray  # since the start


class Section:
    """Snapshots made available as the caller advances through 100 ms.

    times_ms is relative to light onset. Temperature, cumulative damage and the
    lowest temperature since the start, to the end of the step that holds the
    moment, have axes [time, z, point along the line]. The spatial values are those
    in the cell containing each requested sample, without any rendering.
    """

    def __init__(self, run, line, pulse_ms):
        pair = np.asarray(line, float)
        if (
            pair.shape != (2, 2)
            or not np.isfinite(pair).all()
            or np.any(np.abs(pair) > 0.5 * run.grid.width[:2] + 1e-12)
            or np.array_equal(pair[0], pair[1])
        ):
            raise ValueError("Expected two distinct (x,y) points on the patch in mm")
        n = 1 + math.ceil(math.dist(*pair) / run.patch.xy)
        self.xy_mm = np.linspace(*pair, n)
        self.z_mm = run.patch.z.copy()
        # Include the exact end of fractional-ms pulses and of the recording.
        if pulse_ms is None:
            self._targets = np.array([0.0])
        else:
            end = min(pulse_ms, 100.0)
            self._targets = np.r_[
                np.arange(0.0, end), np.arange(end, 100.0, 5.0), 100.0
            ]
        self._elapsed = 0.0
        self._n = 0
        cells, sites = _sites(run, self.xy_mm)
        self._cells = wp.array(cells, dtype=wp.vec4i, device=run.device)
        self._sites = wp.array(sites, dtype=wp.vec2i, device=run.device)
        self._parts = run._parts
        self._frames = wp.empty(
            (len(self._targets), self._cells.size), dtype=wp.vec3, device=run.device
        )
        self._kinds = run._kinds
        self._parent = weakref.ref(run.heat)
        self._nested = weakref.ref(run.nest.fine) if run.nest else None

    @classmethod
    def snapshot(cls, run, line):
        frame = cls(run, line, None)
        # A sleeping nest still holds the earlier dose. Read the parent
        # increment as for a time-resolved section, without lifting it.
        frame._step(run.heat, None if run._dirty else run.nest, 0.0)
        values = frame._frames.numpy().reshape(len(frame.z_mm), len(frame.xy_mm), 3)
        fields = (values[..., k].copy() for k in range(3))
        return Cut(frame.xy_mm, frame.z_mm, *fields)

    @property
    def times_ms(self):
        return self._targets[: self._n].copy()

    @property
    def complete(self):
        return self._n == len(self._targets)

    def _read(self, channel):
        return (
            self._frames[: self._n]
            .numpy()
            .reshape(self._n, len(self.z_mm), len(self.xy_mm), 3)[..., channel]
            .copy()
        )

    @property
    def temperature_c(self):
        return self._read(0)

    @property
    def omega(self):
        return self._read(1)

    @property
    def coldest_c(self):
        return self._read(2)

    def _step(self, grid, nest, dt):
        end = self._elapsed + dt
        while not self.complete and self._targets[self._n] * 0.001 <= end + 1.0e-12:
            f = (
                1.0
                if dt == 0
                else min(
                    1.0, max(0.0, (self._targets[self._n] * 0.001 - self._elapsed) / dt)
                )
            )
            inner = self._nested() if self._nested else grid
            parent = self._parent()
            mode = 1 if nest is not None else (0 if grid is parent else 2)
            wp.launch(
                _sample,
                dim=self._cells.size,
                inputs=[
                    self._cells,
                    self._kinds,
                    grid.next if dt else grid.t,
                    grid.t,
                    grid.history,
                    inner.next if dt else inner.t,
                    inner.t,
                    inner.history,
                    parent.history,
                    self._sites,
                    self._parts,
                    grid.wall.state if grid.wall else grid.history,
                    mode,
                    grid.kinetic,
                    grid.initial_c,
                    dt,
                    f,
                    self._n,
                    self._frames,
                ],
                device=grid.device,
                record_tape=False,
            )
            self._n += 1
        self._elapsed = end
        if self.complete:
            self._cells = self._kinds = self._sites = self._parts = None


class Recorder:
    """One queue shared by both grids, supporting overlapping recordings."""

    def __init__(self, run):
        self.jobs = []
        self.grids = [weakref.ref(run.heat)]
        if run._coarse:
            self.grids.append(weakref.ref(run._coarse.heat))

    def begin(self, run, job):
        self.jobs.append(job)
        for g in self.grids:
            g().recorder = self
        job._step(run.heat, run.nest, 0.0)

    def step(self, grid, nest, dt):
        for job in self.jobs:
            job._step(grid, nest, dt)
        self.jobs = [job for job in self.jobs if not job.complete]
        if not self.jobs:
            for g in self.grids:
                g().recorder = None
