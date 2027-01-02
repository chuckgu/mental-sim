"""Deterministic region readout. Never infer vessel closure or visual colour."""

from dataclasses import dataclass
import numpy as np

from ..engine import wp
from .film import COLDER_C, FROZEN_C
from .heat import Phase
from .region import awake, combined, local_index
from .refill import Components, past, slot, steam
from .wall import WallSamples

wp.set_module_options({"enable_backward": False})


@dataclass(frozen=True)
class Sectors:
    """Wall voxels by [segment, direction]. Empty directions have no estimate."""

    cells: np.ndarray
    volume_mm3: np.ndarray
    fraction_over_one: np.ndarray


@dataclass(frozen=True)
class Regions:
    """For epidermis/dermis arrays index [y,x] in 1 mm² surface columns.

    For blood/wall arrays index Patch.segments. Maxima are sensitive to
    spatial Monte Carlo noise. Fractions use optical voxel volumes.
    fraction_at_boiling is cumulative. vapor_mg is the *present* mass,
    not including recondensed water. cell_peak_sum_mg sums the highest mass
    seen in each voxel, an upper bound on simultaneous vapour.
    """

    volume_mm3: np.ndarray
    temperature_c: np.ndarray
    peak_c: np.ndarray
    minimum_c: np.ndarray
    max_omega: np.ndarray
    mean_conversion: np.ndarray
    fraction_over_one: np.ndarray
    fraction_below_freezing: np.ndarray
    fraction_at_boiling: np.ndarray
    vapor_mg: np.ndarray
    cell_peak_sum_mg: np.ndarray
    fraction_dried: np.ndarray
    fraction_frozen: np.ndarray  # that was once colder than FROZEN_C
    fraction_colder: np.ndarray  # the same for each of COLDER_C, on the last axis
    sectors: Sectors | None = None
    samples: WallSamples | None = None

    @property
    def outside_phase(self):
        """Flag freezing or boiling, where this model omits mechanical effects."""
        return (self.minimum_c <= 0.0) | (self.fraction_at_boiling > 0)


@wp.kernel
def _read(
    nx: int,
    ny: int,
    factor: int,
    h: float,
    tx: int,
    initial: float,
    z_parent: wp.array(dtype=int),
    codes: wp.array(dtype=wp.vec2i),
    kind: wp.array(dtype=int),
    labels: wp.array(dtype=wp.uint16),
    temp: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    corner: wp.vec3i,
    span: wp.vec3i,
    local_temp: wp.array(dtype=float),
    local_h: wp.array(dtype=wp.vec4),
    pending: int,
    phase: Phase,
    local_phase: Phase,
    parts: Components,
    water: wp.array(dtype=float),
    frozen: float,
    colder: wp.vec2,
    stats: wp.array2d(dtype=float),
    counts: wp.array2d(dtype=wp.int64),
):
    i = wp.tid()
    what = int(labels[i])
    code = codes[what]
    if code[0] >= 0:
        x = i % nx
        y = (i / nx) % ny
        z = z_parent[i / (nx * ny)]
        j = (z * (ny / factor) + y / factor) * (nx / factor) + x / factor
        region = code[0]
        if code[1] == 1:
            region += int((float(y) + 0.5) * h) * tx + int((float(x) + 0.5) * h)
        record = history[j]
        value = temp[j]
        part = slot(parts, j, i)
        if part >= 0:
            record = past(parts, part, record)
            if parts.pending == 0:
                value = parts.t[part]
        sub = int(-1)
        if span[0] > 0:
            sub = local_index(x, y, i / (nx * ny), corner, span)
            if sub >= 0:
                if awake(pending, record):
                    record = local_h[sub]
                    value = local_temp[sub]
                else:
                    record = combined(local_h[sub], record)
        k = kind[what]
        omega = float(0.0)
        if k >= 0:
            omega = record[k]
        wp.atomic_max(stats, region, 0, value)
        wp.atomic_max(stats, region, 1, record[0])
        wp.atomic_max(stats, region, 2, -record[1])
        wp.atomic_max(stats, region, 3, omega)
        wp.atomic_add(counts, region, 0, wp.int64(1))
        if initial + record[1] <= 0.0:
            wp.atomic_add(counts, region, 3, wp.int64(1))
        if initial + record[1] <= frozen:
            wp.atomic_add(counts, region, 8, wp.int64(1))
        for c in range(2):
            if initial + record[1] <= colder[c]:
                wp.atomic_add(counts, region, 9 + c, wp.int64(1))
        if phase.vapor.shape[0] == 0:
            # The intentionally linear control flags excursions past 100 °C.
            if initial + record[0] >= 100.0:
                wp.atomic_add(counts, region, 4, wp.int64(1))
        elif record[0] >= phase.limit and water[what] > 0.0:
            stored = phase.vapor[j]
            capacity = phase.available[j]
            if part >= 0:
                stored = steam(parts, part, stored)
            # Only a parent that is not refined has a peak of its own.
            if sub >= 0 and local_phase.vapor[sub][1] >= stored[1]:
                stored = local_phase.vapor[sub]
                capacity = local_phase.available[sub]
            if stored[1] > 0.0:
                # At a mixed cell distribute latent energy in proportion
                # to water mass, not total volume or heat capacity.
                wp.atomic_add(counts, region, 4, wp.int64(1))
                scale = 1048576.0 * water[what] / capacity
                wp.atomic_add(counts, region, 5, wp.int64(scale * stored[0] + 0.5))
                wp.atomic_add(counts, region, 6, wp.int64(scale * stored[1] + 0.5))
                if stored[1] >= capacity:
                    wp.atomic_add(counts, region, 7, wp.int64(1))
        if omega >= 1.0:
            wp.atomic_add(counts, region, 1, wp.int64(1))
        if omega > 0.00000001:
            wp.atomic_add(
                counts, region, 2, wp.int64(16777216.0 * (1.0 - wp.exp(-omega)) + 0.5)
            )


@wp.kernel
def _sectors(
    nx: int,
    ny: int,
    factor: int,
    z_parent: wp.array(dtype=int),
    indices: wp.array(dtype=int),
    bins: wp.array(dtype=int),
    kind: wp.array(dtype=int),
    labels: wp.array(dtype=wp.uint16),
    history: wp.array(dtype=wp.vec4),
    corner: wp.vec3i,
    span: wp.vec3i,
    local_h: wp.array(dtype=wp.vec4),
    pending: int,
    counts: wp.array(dtype=int),
):
    p = wp.tid()
    i = indices[p]
    k = kind[int(labels[i])]
    if k >= 0:
        x = i % nx
        y = (i / nx) % ny
        z = i / (nx * ny)
        j = (z_parent[z] * (ny / factor) + y / factor) * (nx / factor) + x / factor
        record = history[j]
        sub = local_index(x, y, z, corner, span)
        if sub >= 0:
            if pending != 0:
                record = combined(local_h[sub], record)
            else:
                record = local_h[sub]
        if record[k] >= 1.0:
            wp.atomic_add(counts, bins[p], 1)


class Readout:
    def __init__(self, run):
        patch = run.patch
        tx, ty = run.grid.bins
        sizes = {}
        for tag in patch.tags:
            sizes[tag.name] = (len(patch.segments),) if tag.region >= 0 else (ty, tx)
        self.slices = {}
        start = 0
        for name, shape in sizes.items():
            end = start + int(np.prod(shape))
            self.slices[name] = (slice(start, end), shape)
            start = end
        self.n = start
        codes = [
            (self.slices[tag.name][0].start + max(0, tag.region), int(tag.region < 0))
            for tag in patch.tags
        ]
        self.codes = wp.array(
            np.asarray(codes, np.int32), dtype=wp.vec2i, device=run.device
        )

        self.water = wp.array(
            np.array([t.thermal.water_kg_m3 for t in patch.tags], np.float32),
            dtype=float,
            device=run.device,
        )
        if patch.segments:
            self.wall_index = wp.array(patch.wall_index, dtype=int, device=run.device)
            self.wall_bin = wp.array(patch.wall_bin, dtype=int, device=run.device)

    def sectors(self, run, omega):
        patch = run.patch
        if not patch.segments:
            return None
        total = patch.wall_counts.copy()
        if omega is not None:
            hits = np.bincount(
                patch.wall_bin[omega >= 1.0], minlength=total.size
            ).reshape(total.shape)
            ratio = np.divide(
                hits, total, out=np.full(total.shape, np.nan), where=total > 0
            )
            return Sectors(total, total * patch.xy**2 * patch.dz, ratio)
        above = wp.zeros(total.size, dtype=int, device=run.device)
        if self.wall_index.size:
            corner, span, _, history = run._region()
            wp.launch(
                _sectors,
                dim=self.wall_index.size,
                inputs=[
                    patch.x.size,
                    patch.y.size,
                    run.factor,
                    run.grid.parent_z,
                    self.wall_index,
                    self.wall_bin,
                    run._kinds,
                    run._native,
                    run.heat.history,
                    corner,
                    span,
                    history,
                    run._pending,
                    above,
                ],
                device=run.device,
                record_tape=False,
            )
        ratio = np.divide(
            above.numpy().reshape(total.shape),
            total,
            out=np.full(total.shape, np.nan),
            where=total > 0,
        )
        return Sectors(total, total * patch.xy**2 * patch.dz, ratio)

    def read(self, run):
        patch = run.patch
        peak = wp.full((self.n, 4), -1.0e30, dtype=float, device=run.device)
        counts = wp.zeros((self.n, 11), dtype=wp.int64, device=run.device)
        _, ny, nx = patch.labels.shape
        wp.launch(
            _read,
            dim=run._native.size,
            inputs=[
                nx,
                ny,
                run.factor,
                patch.xy,
                run.grid.bins[0],
                run.heat.initial_c,
                run.grid.parent_z,
                self.codes,
                run._kinds,
                run._native,
                run.heat.t,
                run.heat.history,
                *run._region(),
                run._pending,
                run.heat.phase,
                (run.nest.fine if run.nest else run.heat).phase,
                run._parts,
                self.water,
                FROZEN_C,
                wp.vec2(*COLDER_C),
                peak,
                counts,
            ],
            device=run.device,
            record_tape=False,
        )
        hi = peak.numpy().astype(float)
        n = counts.numpy()
        omega = run.heat.wall.voxel_omega() if run.heat.wall is not None else None
        if omega is not None:
            # Geometric wall sites and voxel centres both follow their
            # interpolated temperatures through mesh changes.
            sl = self.slices["wall"][0]
            owner = patch.wall_bin // 8
            hi[sl, 3] = 0.0
            np.maximum.at(hi[sl, 3], owner, omega)
            n[sl, 1] = np.bincount(owner[omega >= 1.0], minlength=len(patch.segments))
            n[sl, 2] = np.bincount(
                owner,
                weights=np.rint(-np.expm1(-omega) * (1 << 24)),
                minlength=len(patch.segments),
            )
        initial = run.heat.initial_c
        hi[:, 0:2] += initial
        hi[:, 2] = initial - hi[:, 2]
        hi[n[:, 0] == 0, :] = np.nan
        volume = n[:, 0] * patch.xy**2 * patch.dz
        fractions = n[:, 1:] / np.maximum(n[:, 0:1], 1)
        fractions[n[:, 0] == 0, :] = np.nan
        mass_mg = patch.xy**2 * patch.dz * 0.001 / (1 << 20)
        fields = [
            volume,
            *hi.T,
            fractions[:, 1] / (1 << 24),
            fractions[:, 0],
            fractions[:, 2],
            fractions[:, 3],
            n[:, 5] * mass_mg,
            n[:, 6] * mass_mg,
            fractions[:, 6],
            fractions[:, 7],
            fractions[:, 8:],
        ]
        return {
            name: Regions(
                *(f[idx].reshape(*shape, *f.shape[1:]) for f in fields),
                sectors=self.sectors(run, omega) if name == "wall" else None,
                samples=run.heat.wall.read()
                if name == "wall" and run.heat.wall is not None
                else None,
            )
            for name, (idx, shape) in self.slices.items()
        }


@wp.kernel
def _ir(
    nx: int,
    ny: int,
    factor: int,
    parent: wp.array(dtype=int),
    base: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    corner: wp.vec3i,
    span: wp.vec3i,
    detailed: wp.array(dtype=float),
    pending: int,
    weights: wp.array(dtype=float),
    image: wp.array(dtype=float),
):
    i = wp.tid()
    x = i % nx
    y = i / nx
    column = (y / factor) * (nx / factor) + x / factor
    plane = (ny / factor) * (nx / factor)
    value = float(0.0)
    for z in range(weights.shape[0]):
        cell = parent[z] * plane + column
        q = base[cell]
        sub = local_index(x, y, z, corner, span)
        if sub >= 0 and awake(pending, history[cell]):
            q = detailed[sub]
        value += q * weights[z]
    image[i] = value


def _pixels(image, h, axis):
    """Exact area overlap. A fractional pixel at the last edge is normalised."""
    m = round(0.1 / h)
    a = np.moveaxis(image, axis, -1)
    n = a.shape[-1]
    if m >= 1 and n % m == 0 and abs(m * h - 0.1) < 1.0e-10:
        result = a.reshape(*a.shape[:-1], n // m, m).mean(axis=-1, dtype=np.float64)
    else:
        q = np.arange(int(np.ceil(n * h * 10 - 1e-10))) * 0.1
        x = np.arange(n) * h
        area = np.minimum(x[None, :] + h, q[:, None] + 0.1) - np.maximum(
            x[None, :], q[:, None]
        )
        area = np.maximum(area, 0.0)
        result = a @ (area / area.sum(axis=1, keepdims=True)).T
    return np.moveaxis(result, -1, axis)


def _surface(heat):
    """Cell centre, extrapolation to the skin face and its native mesh."""
    grid = heat.surface_parent or heat
    mesh = grid.mesh
    delta = grid.t[: grid.nxy].numpy().reshape(mesh.shape[1:]).astype(float)
    shift = 0.0
    if grid.top is not None:
        flux = grid.top.numpy().sum(axis=1, dtype=float)
        loss = flux[:, 0] * delta.ravel() + flux[:, 1]
        shift = (
            -loss.reshape(delta.shape)
            * (mesh.dz_mm[0] * 0.5e-3)
            / ((mesh.pitch_mm * 1e-3) ** 2 * mesh.k[0])
        )
    return delta, shift, mesh


def infrared(run, depth_um):
    if depth_um is None:
        centre, shift, mesh = _surface(run.heat)
        coarse = centre + shift
        return run.heat.initial_c + _pixels(
            _pixels(coarse, mesh.pitch_mm, 1), mesh.pitch_mm, 0
        )

    if not 0 < depth_um < float("inf"):
        raise ValueError("Expected a positive infrared penetration depth")
    patch = run.patch
    # Exact slab weights for exp(-z / depth). Truncate only below 1e-11.
    n = min(len(patch.z), max(1, int(np.ceil(26 * depth_um / (1000 * patch.dz)))))
    w = np.exp(-np.arange(n) * patch.dz * 1000 / depth_um)
    weights = wp.array(w / w.sum(), dtype=float, device=run.device)
    corner, span, fine, _ = run._region()
    _, ny, nx = patch.labels.shape
    frame = wp.empty(nx * ny, dtype=float, device=run.device)
    wp.launch(
        _ir,
        dim=frame.size,
        inputs=[
            nx,
            ny,
            run.factor,
            run.grid.parent_z,
            run.heat.t,
            run.heat.history,
            corner,
            span,
            fine,
            run._pending,
            weights,
            frame,
        ],
        device=run.device,
        record_tape=False,
    )
    columns = frame.numpy().reshape(ny, nx)
    if run.heat.surface_parent is not None:
        # Reconstruct the within-cell gradient for the exponential channel
        # without writing into the coarsened state.
        _, shift, mesh = _surface(run.heat)
        m = round(mesh.pitch_mm / patch.xy)
        count = min(n, round(mesh.dz_mm[0] / patch.dz))
        projected = np.dot(w[:count] / w.sum(), 1 - 2 * patch.z[:count] / mesh.dz_mm[0])
        columns = (
            columns + np.repeat(np.repeat(shift, m, axis=0), m, axis=1) * projected
        )
    return run.heat.initial_c + _pixels(_pixels(columns, patch.xy, 1), patch.xy, 0)
