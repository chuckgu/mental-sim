"""Single-pass RGB sensitivity on the same wet-aperture rays as the dust.

Bands are idealized, not a measured scope response. The reduced scattering
approximation is applied to whole-blood volume, never an erythrocyte count.
"""

from dataclasses import dataclass
import numpy as np

from ..engine import wp
from .turbidity import ROI, SCALE

RGB = ("red", "green", "blue")
BANDS_NM = ((600, 640), (520, 560), (440, 480))
ABSORPTION_MM = (1.6, 21.1, 31.5)
REDUCED_MM = 1.3
GAIN = 4096.0


def beer(path_mm, *, reduced=REDUCED_MM):
    """Last dimension RGB. path_mm is the whole-blood equivalent length."""
    v = np.asarray(path_mm, dtype=float)
    if (
        not np.isfinite(v).all()
        or np.any(v < 0)
        or not np.isfinite(reduced)
        or reduced < 0
    ):
        raise ValueError("Invalid optical path")
    return np.exp(-v[..., None] * (np.array(ABSORPTION_MM) + reduced))


@dataclass(frozen=True, slots=True)
class Channels:
    dust: tuple[float, float, float]
    blood: tuple[float, float, float]
    combined: tuple[float, float, float]


def channels(dust_tau, path_mm, total, *, reduced=REDUCED_MM):
    """Inputs hold open rays only. An occluded ray contributes zero light."""
    if len(dust_tau) != len(path_mm) or len(dust_tau) > total:
        raise ValueError("Mismatched aperture")
    if not total:
        return None
    d = np.exp(-np.asarray(dust_tau, dtype=float))
    b = beer(path_mm, reduced=reduced)
    return Channels(
        (float(d.sum() / total),) * 3,
        # Identical reduction order for unobscured and combined bundles.
        tuple(float(b[:, i].sum() / total) for i in range(3)),
        tuple(float((b[:, i] * d).sum() / total) for i in range(3)),
    )


@wp.kernel
def _voxel(
    c: wp.array3d(dtype=wp.float64),
    scale: wp.float64,
    value: wp.array3d(dtype=wp.int64),
):
    i, j, k = wp.tid()
    value[i, j, k] = wp.int64(scale * c[i, j, k] + wp.float64(0.5))


class PathLength:
    """Use the wet DDA, with c times voxel volume in place of packet area."""

    def __init__(self, blood, meter):
        if blood.water is not meter.cloud.water:
            raise ValueError("Mismatched optical fields")
        self.blood = blood
        self.meter = meter
        self.field = wp.empty_like(meter.fields[0])
        self.length = wp.empty_like(meter.tau)
        self.mm = np.zeros(ROI.shape)

    def read(self):
        f = self.blood.water
        f._launch(
            _voxel,
            self.blood.concentration,
            wp.float64(SCALE * GAIN * f.box.pitch**3),
            self.field,
        )
        self.meter._cast(
            f.kind, self.length, self.meter.ledge, fields=(self.field, self.field)
        )
        self.mm = self.length.numpy()[..., 0].astype(float) / GAIN
        return self.mm


@dataclass(frozen=True, slots=True)
class Reading:
    field: Channels
    field_q1: Channels
    floor: Channels | None
    floor_q1: Channels | None
    half_field: Channels
    half_floor: Channels | None
    floor_rays: int
    open_rays: int


def observe(meter, path, depth=None):
    """Only field.combined is a permitted transmission observation."""
    if path.meter is not meter:
        raise ValueError("Mismatched camera")
    tau = meter.observe()
    length = path.read()
    d = tau.sum(axis=2)[ROI]
    half = meter.half_tau.sum(axis=2)[ROI]
    b = length[ROI]
    n = len(d)
    floor = low = partial = None
    count = opened = 0
    if depth is not None:
        # The reference stock may have changed since the last sample.
        meter.reference = None
        detail = meter.floor_detail(tau, depth)
        count = detail.rays
        ref = meter.reference
        ok = ROI & (ref >= depth - 1e-5) & (abs(meter.ledge.numpy() - ref) <= 1e-5)
        opened = int(ok.sum())
        powder = tau[ok].sum(axis=1)
        coat = meter.cover_tau[ok]
        floor = channels(powder + coat[:, 0], length[ok], count)
        low = channels(0.5 * powder + coat[:, 0], length[ok], count)
        partial = channels(
            meter.half_tau[ok].sum(axis=1) + coat[:, 1], length[ok], count
        )
    return Reading(
        channels(d, b, n),
        channels(0.5 * d, b, n),
        floor,
        low,
        channels(half, b, n),
        partial,
        count,
        opened,
    )
