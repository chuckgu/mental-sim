"""Deterministic region readout. Never infer vessel closure or visual colour."""

from dataclasses import dataclass
import numpy as np

from ..engine import wp
from .region import combined, local_index

wp.set_module_options({"enable_backward": False})


@dataclass(frozen=True)
class Regions:
    """For epidermis/dermis arrays index [y,x] in 1 mm² surface columns.

    For blood/wall arrays index Patch.segments. Maxima are sensitive to
    spatial Monte Carlo noise. Fractions use optical voxel volumes.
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

    @property
    def outside_phase(self):
        """Location may require latent heat. No ice or vapour is simulated."""
        return (self.minimum_c <= 0.0) | (self.peak_c >= 100.0)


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
        if span[0] > 0:
            sub = local_index(x, y, i / (nx * ny), corner, span)
            if sub >= 0:
                if pending != 0:
                    record = combined(local_h[sub], record)
                else:
                    record = local_h[sub]
                    value = local_temp[sub]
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
        if initial + record[0] >= 100.0:
            wp.atomic_add(counts, region, 4, wp.int64(1))
        if omega >= 1.0:
            wp.atomic_add(counts, region, 1, wp.int64(1))
        if omega > 0.00000001:
            wp.atomic_add(
                counts, region, 2, wp.int64(16777216.0 * (1.0 - wp.exp(-omega)) + 0.5)
            )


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

    def read(self, run):
        patch = run.patch
        peak = wp.full((self.n, 4), -1.0e30, dtype=float, device=run.device)
        counts = wp.zeros((self.n, 5), dtype=wp.int64, device=run.device)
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
                int(run._dirty),
                peak,
                counts,
            ],
            device=run.device,
            record_tape=False,
        )
        hi = peak.numpy().astype(float)
        n = counts.numpy()
        initial = run.heat.initial_c
        hi[:, 0:2] += initial
        hi[:, 2] = initial - hi[:, 2]
        hi[n[:, 0] == 0, :] = np.nan
        volume = n[:, 0] * patch.xy**2 * patch.dz
        fractions = n[:, 1:] / np.maximum(n[:, 0:1], 1)
        fields = [
            volume,
            *hi.T,
            fractions[:, 1] / (1 << 24),
            fractions[:, 0],
            fractions[:, 2],
            fractions[:, 3],
        ]
        return {
            name: Regions(*(f[idx].reshape(shape) for f in fields))
            for name, (idx, shape) in self.slices.items()
        }
