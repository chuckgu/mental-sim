"""Finite packet support for submerged pinhole observations and floor coverage.

The fluid grid stores integrated projected area. The reconstruction width,
unlike the sampling lattice, has physical units and never follows grid pitch.
"""

from dataclasses import dataclass

import numpy as np

from ..engine import wp
from .cloud import SUSPENDED, DEPOSITED, MINERAL
from .current import FREE
from .turbidity import Meter, ROI, SCALE, WIDTH, QEXT

SUPPORT_MM = 2.0 / 3.0
ROOF_MM = 0.05  # assumed exclusion distance behind the submerged lens
OPTICS = "wet-aperture/2"
SEED = 20261230
FACTOR = 1024


def half_mask(n, prefix=None, seed=SEED):
    """Simple random half without replacement. Match a common cutting prefix
    even if different control arms later discharge different marrow volumes.
    """
    if prefix is None:
        prefix = n
    if not 0 <= prefix <= n:
        raise ValueError("Invalid common release prefix")
    out = np.zeros(n, dtype=np.int32)
    rng = np.random.default_rng(seed)
    k = (prefix + 1) // 2
    out[rng.permutation(prefix)[:k]] = 1
    out[prefix + rng.permutation(n - prefix)[: (n + 1) // 2 - k]] = 1
    return out


@wp.func
def _clear(
    kind: wp.array3d(dtype=int),
    point: wp.vec3,
    end: wp.vec3,
    dest: wp.vec3i,
):
    # DDA from the issuing centre to the centre of the overlapped subvolume.
    # Coordinates here are measured from the lower corner of cell (1,1,1).
    c = wp.vec3i(int(point[0]) + 1, int(point[1]) + 1, int(point[2]) + 1)
    n = wp.abs(c[0] - dest[0]) + wp.abs(c[1] - dest[1]) + wp.abs(c[2] - dest[2])
    if n < 2:
        return True
    d = end - point
    sign = wp.vec3i(0)
    next_t = wp.vec3(1.0e8)
    delta = wp.vec3(1.0e8)
    for axis in range(3):
        if dest[axis] != c[axis]:
            sign[axis] = wp.where(dest[axis] > c[axis], 1, -1)
            edge = float(c[axis] - wp.where(sign[axis] < 0, 1, 0))
            next_t[axis] = (edge - point[axis]) / d[axis]
            delta[axis] = 1.0 / wp.abs(d[axis])
    for step in range(n - 1):
        side = wp.where(next_t[0] <= next_t[1], 0, 1)
        if next_t[2] < next_t[side]:
            side = 2
        c[side] += sign[side]
        next_t[side] += delta[side]
        if kind[c[0], c[1], c[2]] != FREE:
            return False
    return True


@wp.func
def _weight(
    kind: wp.array3d(dtype=int),
    point: wp.vec3,
    low: wp.vec3,
    high: wp.vec3,
    i: int,
    j: int,
    k: int,
):
    if kind[i, j, k] != FREE:
        return 0.0
    right = wp.vec3(float(i), float(j), float(k))
    a = wp.max(low, right - wp.vec3(1.0))
    b = wp.min(high, right)
    extent = b - a
    if extent[0] <= 0.0 or extent[1] <= 0.0 or extent[2] <= 0.0:
        return 0.0
    if not _clear(kind, point, 0.5 * (a + b), wp.vec3i(i, j, k)):
        return 0.0
    # The fixture's outer box has no optical samples beyond the walls.
    # Fold its clipped kernel support back into the domain. A uniform
    # coating stays uniform right to the corners instead of edge brightening.
    for axis in range(3):
        end = float(kind.shape[axis] - 2)
        if low[axis] < 0.0:
            extent[axis] += wp.max(
                0.0, wp.min(right[axis], -low[axis]) - (right[axis] - 1.0)
            )
        if high[axis] > end:
            extent[axis] += wp.max(
                0.0, right[axis] - wp.max(right[axis] - 1.0, 2.0 * end - high[axis])
            )
    return extent[0] * extent[1] * extent[2]


@wp.kernel
def _spread(
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    signed_area: wp.array(dtype=wp.int64),
    sample: wp.array(dtype=int),
    origin: wp.vec3,
    h: float,
    width: float,
    roof_z: float,
    kind: wp.array3d(dtype=int),
    bins: wp.array4d(dtype=wp.int64),
    lost: wp.array(dtype=int),
):
    p = wp.tid()
    state = status[p]
    if state != SUSPENDED and state != DEPOSITED:
        return
    # This is an optical mask only. The carrier, drag and material
    # ledgers still include what has floated against the box lid.
    if state == SUSPENDED and position[p][2] > roof_z:
        return
    area = signed_area[p]
    channel = int(0)
    if area < wp.int64(0):
        channel = 1
        area = -area
    if state == DEPOSITED:
        channel = 2
    else:
        area *= wp.int64(2)
    if area == wp.int64(0):
        return
    u = (position[p] - origin) / h
    r = wp.vec3(0.5 * width / h)
    low = u - r
    high = u + r
    first = wp.vec3i()
    last = wp.vec3i()
    for axis in range(3):
        first[axis] = wp.max(1, int(wp.floor(low[axis])) + 1)
        last[axis] = wp.min(kind.shape[axis] - 1, int(wp.ceil(high[axis])) + 1)
    weight = wp.float64(0.0)
    for i in range(first[0], last[0]):
        for j in range(first[1], last[1]):
            for k in range(first[2], last[2]):
                weight += wp.float64(_weight(kind, u, low, high, i, j, k))
    if weight <= wp.float64(0.0):
        wp.atomic_add(lost, 0, 1)
        return
    # Round a running partition, never the shares independently. Differences
    # telescope exactly to the issuing area, including beside walls.
    running = wp.float64(0.0)
    sent = wp.int64(0)
    for i in range(first[0], last[0]):
        for j in range(first[1], last[1]):
            for k in range(first[2], last[2]):
                w = _weight(kind, u, low, high, i, j, k)
                if w > 0.0:
                    running += wp.float64(w)
                    stop = wp.int64(
                        wp.float64(area) * running / weight + wp.float64(0.5)
                    )
                    part = stop - sent
                    wp.atomic_add(bins, channel, i, j, k, part)
                    if sample[p] != 0:
                        wp.atomic_add(bins, channel + 3, i, j, k, part * wp.int64(2))
                    sent = stop
    if sent != area:
        wp.atomic_add(lost, 0, 1)


@dataclass(frozen=True, slots=True)
class Sight:
    rays: int
    open: float | None
    haze: float | None
    cover: float | None
    visible: float | None
    visible_q1: float | None


def sight(reference, current, tau, coating, depth):
    """Losses in isolation and joint visible fraction share the same ray mask.

    The two losses can overlap. Their sum cannot reconstruct visibility.
    """
    selected = ROI & (reference >= depth - 1.0e-5)
    n = int(selected.sum())
    if not n:
        return Sight(0, None, None, None, None, None)
    ok = selected & (abs(current - reference) <= 1.0e-5)
    haze = tau[ok].sum(axis=1)
    bed = coating[ok]
    return Sight(
        n,
        int(ok.sum()) / n,
        float(-np.expm1(-haze).sum(dtype=float) / n),
        float(-np.expm1(-bed).sum(dtype=float) / n),
        float(np.exp(-(haze + bed)).sum(dtype=float) / n),
        # Change suspended extinction on the same open rays, never the
        # projected area of settled matter or the geometric mask.
        float(np.exp(-(0.5 * haze + bed)).sum(dtype=float) / n),
    )


class Aperture(Meter):
    """Suspended mineral, suspended marrow and deposited cross section.

    The second estimate is diagnostic only. It never enters policy inputs.
    """

    scale = SCALE * FACTOR

    def __init__(
        self, cloud, *, width=SUPPORT_MM, prefix=None, seed=SEED, roof_mm=ROOF_MM
    ):
        if not 0.0 <= roof_mm <= 0.1:
            raise ValueError("Invalid ceiling exclusion")
        self.roof_z = float(np.float32(-cloud.water.box.lower[2] - roof_mm))
        if not 0.0 < width <= 2.0 or QEXT != (2.0, 2.0):
            raise ValueError("Invalid optical support or extinction assumption")
        super().__init__(cloud)
        self.width = float(width)
        d = cloud.device
        unit = self.sections(cloud.source)
        if np.abs(unit).sum() > 2.0**60:
            raise ValueError("Optical accumulator would overflow")
        self.area = wp.array(unit, dtype=wp.int64, device=d)
        self.selected = half_mask(len(unit), prefix, seed)
        self.mask = wp.array(self.selected, dtype=int, device=d)
        self.weight = wp.zeros((6, *cloud.water.box.shape), dtype=wp.int64, device=d)
        self.fields = [self.weight[k] for k in range(3)]
        self.half_fields = [self.weight[k + 3] for k in range(3)]
        self.bins = self.fields[:2]
        self.lost = wp.zeros(1, dtype=int, device=d)
        self.aux = wp.empty_like(self.tau)
        self.coat = wp.empty_like(self.tau)
        self.half_tau = np.zeros((WIDTH, WIDTH, 2), np.float32)
        self.cover_tau = np.zeros_like(self.half_tau)

    def sections(self, source):
        """Fixed-point cross section of every packet. The sign tells the phase."""
        sign = np.where(source.phase == MINERAL, 1.0, -1.0)
        area = sign * 1.5 * source.volume_mm3 / source.diameter_mm
        return np.rint(area * self.scale).astype(np.int64)

    def observe(self):
        p = self.cloud
        f = p.water
        self.weight.zero_()
        self.lost.zero_()
        if p.end:
            wp.launch(
                _spread,
                p.end,
                inputs=[
                    p.position,
                    p.status,
                    self.area,
                    self.mask,
                    f.origin,
                    f.box.pitch,
                    self.width,
                    self.roof_z,
                    f.kind,
                    self.weight,
                    self.lost,
                ],
                device=p.device,
                record_tape=False,
            )
        self._cast(f.kind, self.tau, self.ledge)
        self._cast(f.kind, self.aux, self.ledge, fields=self.half_fields[:2])
        self._cast(
            f.kind, self.coat, self.ledge, fields=(self.fields[2], self.half_fields[2])
        )
        if self.lost.numpy()[0]:
            raise RuntimeError(
                "Optical area has no open support or failed conservation"
            )
        self.half_tau = self.aux.numpy() / FACTOR
        self.cover_tau = self.coat.numpy() / FACTOR
        return self.tau.numpy() / FACTOR

    def floor_detail(self, tau, depth, *, half=False):
        if self.reference is None:
            ref = wp.empty_like(self.ledge)
            self._cast(self.cloud.water.solid, wp.empty_like(self.tau), ref)
            self.reference = ref.numpy().copy()
        return sight(
            self.reference,
            self.ledge.numpy(),
            self.half_tau if half else tau,
            self.cover_tau[:, :, int(half)],
            depth,
        )

    def roof_volumes(self, state=None):
        """Volume within the suspended ledger. Never an additional sink."""
        p = self.cloud
        n = p.end
        x = state.position_mm if state is not None else p.position.numpy()[:n]
        status = state.status if state is not None else p.status.numpy()[:n]
        mask = (status == SUSPENDED) & (x[:, 2] > self.roof_z)
        v = p.source.volume_mm3[:n][mask]
        mineral = p.source.phase[:n][mask] == MINERAL
        return float(v[mineral].sum()), float(v[~mineral].sum())

    @property
    def roof_mm3(self):
        return sum(self.roof_volumes())

    def area_error(self, *, half=False):
        """Compare deposited and suspended area fields to the source in mm²."""
        p = self.cloud
        src = p.source
        n = p.end
        status = p.status.numpy()[:n]
        visible = (status == SUSPENDED) & (p.position.numpy()[:n, 2] <= self.roof_z)
        phase = src.phase[:n]
        sigma = 1.5 * src.volume_mm3[:n] / src.diameter_mm[:n]
        if half:
            sigma = sigma * (2 * self.selected[:n])
        fields = self.half_fields if half else self.fields
        err = []
        for zone, field in enumerate(fields):
            if zone == 2:
                expected = sigma[status == DEPOSITED].sum()
            else:
                expected = QEXT[zone] * sigma[visible & (phase == zone)].sum()
            value = field.numpy().sum() / self.scale
            err.append(abs(value - expected) / expected if expected else abs(value))
        return float(max(err))
