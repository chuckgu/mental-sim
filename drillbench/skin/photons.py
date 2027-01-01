"""Steady light transport. Lengths in mm and energy in J.

Woodcock tracking in one refractive medium. Both planar boundaries can
reflect internally. Lateral boundaries score escapes or reflect specularly.
Continuous coordinates, piecewise extinction majorants, no ray marching
step that might jump over a sub-voxel absorber.

At a candidate event with local extinction a+s under majorant M, accept
with probability (a+s)/M. Score a/(a+s) of the weight and scatter the
rest. Below 1/16 of nominal weight draw absorption or scattering instead.
Splitting at increasing radii improves the precision in the weak halo.
Both daughters inherit the same batch. Integer quanta make reductions
commutative, including when packets are scheduled in a different order.
"""

from dataclasses import dataclass
import math
import numpy as np
from ..engine import wp
from .region import local_index

wp.set_module_options({"enable_backward": False})
QUANTA = wp.constant(1 << 29)
LIMIT = wp.constant(1 << 18)
BINS = wp.constant(6)  # up, down, lateral, incomplete, outside, deep absorption


@wp.func
def _draw(state: wp.uint32):
    # PCG RXS-M-XS, full-period 32-bit LCG transition. Warp's
    # rand_init(state) is the permuted *output* of this transition.
    # Feeding the output back as state creates short cycles. The signed
    # literal is 2891336453 modulo 2**32.
    word = wp.rand_init(int(state))
    state = state * wp.uint32(747796405) + wp.uint32(-1403630843)
    return state, float(word >> wp.uint32(8)) * (1.0 / 16777216.0)


@dataclass(frozen=True)
class Optical:
    """Bulk coefficients, not reduced scattering. Input unit is inverse cm."""

    absorption_cm: float
    scattering_cm: float
    g: float

    def __post_init__(self):
        if not (
            0 <= self.absorption_cm < math.inf
            and 0 <= self.scattering_cm < math.inf
            and -1 < self.g < 1
        ):
            raise ValueError("Invalid optical coefficients")


@dataclass(frozen=True)
class Beam:
    """Uniform disk in the plane normal to the beam. Polar tilt from +z."""

    diameter_mm: float
    fluence_j_cm2: float
    center_mm: tuple[float, float] = (0.0, 0.0)
    tilt_deg: float = 0.0
    azimuth_deg: float = 0.0

    def __post_init__(self):
        if not (
            0 < self.diameter_mm < math.inf
            and 0 < self.fluence_j_cm2 < math.inf
            and len(self.center_mm) == 2
            and all(map(math.isfinite, self.center_mm))
            and 0 <= self.tilt_deg < 90
            and math.isfinite(self.azimuth_deg)
        ):
            raise ValueError("Invalid beam")

    @property
    def energy_j(self):
        return self.fluence_j_cm2 * math.pi * (self.diameter_mm / 20) ** 2

    @property
    def axes(self):
        angle = math.radians(self.azimuth_deg)
        return np.array([math.cos(angle), math.sin(angle)])

    @property
    def ellipse_mm(self):
        a, b = self.axes
        r = 0.5 * self.diameter_mm
        return r / math.cos(math.radians(self.tilt_deg)) * self.axes, r * np.array(
            [-b, a]
        )


def entry(beam, index):
    """Unpolarized air-to-tissue reflectance and direction inside."""
    if not 1 <= index < math.inf:
        raise ValueError("The exterior is air")
    theta = math.radians(beam.tilt_deg)
    ci, st = math.cos(theta), math.sin(theta) / index
    ct = math.sqrt(1.0 - st**2)
    rs = (ci - index * ct) / (ci + index * ct)
    rp = (index * ci - ct) / (index * ci + ct)
    return (rs**2 + rp**2) / 2, (*list(st * beam.axes), ct)


@wp.func
def _reflect(c: float, eta: float):
    if eta == 1.0:
        return 0.0
    v = 1.0 - eta * eta * wp.max(1.0 - c * c, 0.0)
    if v <= 0.0:
        return 1.0
    t = wp.sqrt(v)
    s = (eta * c - t) / (eta * c + t)
    p = (eta * t - c) / (eta * t + c)
    return (s * s + p * p) * 0.5


@wp.func
def _rotate(u: wp.vec3, g: float, a: float, b: float):
    mu = 2.0 * a - 1.0
    if wp.abs(g) > 0.0001:
        d = (1.0 - g * g) / (1.0 + g * mu)
        mu = wp.clamp(0.5 * (1.0 + g * g - d * d) / g, -1.0, 1.0)
    s = wp.sqrt(wp.max(0.0, 1.0 - mu * mu))
    phi = 6.283185307179586 * b
    # Avoid a pole at either end of the beam.
    v = wp.vec3(0.0, -u[2], u[1])
    if wp.abs(u[0]) > 0.8:
        v = wp.vec3(u[2], 0.0, -u[0])
    v = wp.normalize(v)
    return wp.normalize(mu * u + s * (wp.cos(phi) * v + wp.sin(phi) * wp.cross(u, v)))


@wp.kernel
def _tiles(
    nx: int,
    ny: int,
    labels: wp.array(dtype=wp.uint16),
    coeff: wp.array(dtype=wp.vec4),
    out: wp.array(dtype=wp.uint16),
    extinction: wp.array(dtype=float),
):
    # A 64:1 cache for homogeneous xy tiles. Heterogeneous tiles fall
    # back to exact per-voxel lookup (including epidermis and wall).
    j = wp.tid()
    start = j / (nx / 8) * (nx * 8) + (j % (nx / 8)) * 8
    a = int(labels[start])
    peak = float(0.0)
    for i in range(64):
        b = int(labels[start + (i / 8) * nx + i % 8])
        if a != b:
            a = 65535
        m = coeff[b]
        peak = wp.max(peak, m[1])
    wp.atomic_max(extinction, j / ((nx / 8) * (ny / 8)), peak)
    out[j] = wp.uint16(a)


@wp.struct
class _Voids:
    start: int
    rate: float
    mu: wp.array(dtype=float)


@wp.func
def _scatter(u: wp.vec3, tissue: int, m: wp.vec4, a: float, b: float, voids: _Voids):
    # Condition on a scattering event. A new void collision does not
    # replace the original host scatterers. Re-use a uniform draw within
    # the selected component, then sample the azimuth independently.
    z = a
    if tissue >= voids.start:
        p = wp.min(1.0, voids.rate / (m[1] - m[0]))
        if a < p or p >= 1.0:
            t = a / p * float(voids.mu.shape[0] - 1)
            i = wp.min(int(t), voids.mu.shape[0] - 2)
            mu = wp.lerp(voids.mu[i], voids.mu[i + 1], t - float(i))
            return _rotate(u, 0.0, 0.5 * (mu + 1.0), b)
        z = (a - p) / (1.0 - p)
    return _rotate(u, m[2], z, b)


@wp.struct
class _Packet:
    p: wp.vec3
    u: wp.vec3
    state: wp.uint32
    weight: int
    index: int


@wp.func
def _fold(position: wp.vec3, direction: wp.vec3, width: wp.vec3):
    # Even reflection of each unfolded free path, also after multiple
    # crossings within one free flight. Only x and y are mirrored.
    p = position
    u = direction
    for axis in range(2):
        w = width[axis]
        s = p[axis] - wp.floor(p[axis] / (2.0 * w)) * (2.0 * w)
        if s >= w:
            s = 2.0 * w - s
            u[axis] = -u[axis]
        p[axis] = wp.clamp(s, 0.0, w)
    return p, u


@wp.kernel
def _follow(
    labels: wp.array(dtype=wp.uint16),
    coeff: wp.array(dtype=wp.vec4),
    scale: float,
    voids: _Voids,
    width: wp.vec3,
    optical_depth: float,
    substrate: int,
    shape: wp.vec3i,
    lateral: int,
    half_space: int,
    eta: wp.vec2,
    center: wp.vec2,
    axis1: wp.vec2,
    axis2: wp.vec2,
    direction: wp.vec3,
    seed: int,
    batches: int,
    deposit: wp.array(dtype=wp.int64),
    escaped: wp.array(dtype=wp.int64),
    # Cumulative vertical bin number and lateral aggregation factors.
    parent_z: wp.array(dtype=int),
    heat: wp.vec3i,
    corner: wp.vec3i,
    span: wp.vec3i,
    resolved: wp.array(dtype=wp.int64),
    surface: wp.array(dtype=wp.int64),
    entry_map: wp.array(dtype=int),
    pixels: wp.vec2i,
    tissue_bin: wp.array(dtype=int),
    regions: wp.array(dtype=wp.int64),
    tiles: wp.vec2i,
    flood: int,
    tiny: wp.array(dtype=wp.uint16),
    cached: int,
    zones: wp.vec3,
    decay: wp.vec2,
    radius: float,
    depth_slope: float,
    stage: int,
    packets: wp.array(dtype=_Packet),
    survivors: wp.array(dtype=_Packet),
    number: wp.array(dtype=int),
    resume: int,
    steps: int,
    carry: wp.array(dtype=_Packet),
    left: wp.array(dtype=int),
    slot: int,
):
    i = wp.tid()
    # Only live paths from the preceding launch initialise a packet.
    # Keep the upper bound fixed for a short batch of launches, then
    # shrink it on the host. The launches run on the same stream.
    if slot > 0:
        if i >= left[slot - 1]:
            return
    state = wp.rand_init(seed, i)
    state, r0 = _draw(state)
    state, phi0 = _draw(state)
    r = wp.sqrt(r0)
    phi = 6.283185307179586 * phi0
    uv = center + r * (wp.cos(phi) * axis1 + wp.sin(phi) * axis2)
    if flood != 0:
        state, fx = _draw(state)
        state, fy = _draw(state)
        uv = wp.vec2(fx * width[0], fy * width[1])
    p = wp.vec3(uv[0], uv[1], 0.0)
    u = direction
    weight = int(QUANTA)
    if resume == 0 and stage == 0 and pixels[0] > 0:
        # Outside the sample there is no entry interface. Count whole
        # primaries, before Fresnel loss. Do not reassign them to an edge.
        if flood == 0 and (
            uv[0] < 0.0 or uv[0] >= width[0] or uv[1] < 0.0 or uv[1] >= width[1]
        ):
            wp.atomic_add(escaped, (i % batches) * BINS + 4, wp.int64(1))
            return
        # One incident count per primary photon, before any splitting.
        ix = wp.clamp(int(uv[0] * float(pixels[0]) / width[0]), 0, pixels[0] - 1)
        iy = wp.clamp(int(uv[1] * float(pixels[1]) / width[1]), 0, pixels[1] - 1)
        wp.atomic_add(entry_map, iy * pixels[0] + ix, 1)
    if resume != 0:
        old = packets[i]
        p = old.p
        u = old.u
        state = old.state
        weight = old.weight
        i = old.index
    elif stage > 0:
        old = packets[i / 2]
        p = old.p
        u = old.u
        state = old.state
        weight = old.weight
        if i % 2 == 0:
            weight = weight / 2
        else:
            weight = weight - weight / 2
            state = wp.rand_init(int(old.state), -stage)
        i = old.index
    outcome = int(3)
    n = int(0)
    while n < steps:
        n += 1
        if radius > 0.0 and weight >= 2:
            dx = p[0] - center[0]
            dy = p[1] - center[1]
            # Avoid multiplying deep walks which never return to the
            # superficial layers. A packet can split later on its ascent.
            limit = radius + depth_slope * p[2]
            if dx * dx + dy * dy > limit * limit:
                more = _Packet()
                more.p = p
                more.u = u
                more.state = state
                more.weight = weight
                more.index = i
                saved = wp.atomic_add(number, 0, 1)
                survivors[saved] = more
                return
        state, draw_path = _draw(state)
        path = -wp.log(1.0 - draw_path) * scale
        if scale == 0.0:
            path = 1.0e15
        low = p[2] > zones[0] or (p[2] == zones[0] and u[2] > 0.0)
        path *= wp.where(low, decay[1], decay[0])
        z = p[2] + path * u[2]
        if (z < zones[0] and low) or (z >= zones[0] and not low and u[2] > 0.0):
            # Memoryless flight: resample at an internal rate boundary.
            path = (zones[0] - p[2]) / u[2]
            p = wp.vec3(p[0] + path * u[0], p[1] + path * u[1], zones[0])
            if lateral != 0 and (
                p[0] < 0.0 or p[0] >= width[0] or p[1] < 0.0 or p[1] >= width[1]
            ):
                if lateral == 1:
                    outcome = 2
                    break
                p, u = _fold(p, u, width)
            continue
        hit = int(-1)
        if z < 0.0:
            path = -p[2] / u[2]
            hit = 0
        elif half_space == 0 and z >= optical_depth:
            path = (optical_depth - p[2]) / u[2]
            hit = 1
        p = p + u * path
        if lateral != 0 and (
            p[0] < 0.0 or p[0] >= width[0] or p[1] < 0.0 or p[1] >= width[1]
        ):
            if lateral == 1:
                outcome = 2
                break
            p, u = _fold(p, u, width)
        if hit >= 0:
            state, draw_boundary = _draw(state)
            if draw_boundary >= _reflect(wp.abs(u[2]), eta[hit]):
                outcome = hit
                break
            p = wp.vec3(p[0], p[1], float(hit) * optical_depth)
            u = wp.vec3(u[0], u[1], -u[2])
            continue
        j = int(0)
        x = int(0)
        y = int(0)
        iz = int(0)
        # Only the optically homogeneous, isothermal continuation
        # needs no array of voxels and no thermal source index.
        deep = substrate >= 0 and p[2] >= width[2]
        if half_space == 0 and not deep:
            j = wp.clamp(int(p[2] * float(shape[2]) / width[2]), 0, shape[2] - 1)
            iz = j
            if lateral != 0:
                x = wp.min(int(p[0] * float(shape[0]) / width[0]), shape[0] - 1)
                y = wp.min(int(p[1] * float(shape[1]) / width[1]), shape[1] - 1)
                j = (j * shape[1] + y) * shape[0] + x
        tissue = int(65535)
        if deep:
            tissue = substrate
        elif cached != 0:
            tissue = int(
                tiny[((iz * (shape[1] >> 3) + (y >> 3)) * (shape[0] >> 3)) + (x >> 3)]
            )
        if tissue == 65535:
            tissue = int(labels[j])
        m = coeff[tissue]
        state, xi = _draw(state)
        draw = xi * wp.where(low, zones[2], zones[1])
        if draw >= m[1]:
            continue
        loss = int(0)
        if weight > (QUANTA >> (4 + stage)):
            loss = wp.min(weight, int(float(weight) * m[3] + 0.5))
        elif draw < m[0]:
            loss = weight
        if loss > 0:
            if deep and flood != 2:
                wp.atomic_add(escaped, (i % batches) * BINS + 5, wp.int64(loss))
            elif half_space == 0 and flood != 2:
                if heat[0] > 0:
                    j = (parent_z[iz] * heat[1] + y / heat[2]) * heat[0] + x / heat[2]
                wp.atomic_add(deposit, j, wp.int64(loss))
                if span[0] > 0:
                    fine = local_index(x, y, iz, corner, span)
                    if fine >= 0:
                        # A second view of the same energy, not another
                        # source. The thermal solve replaces these parents.
                        wp.atomic_add(resolved, fine, wp.int64(loss))
                if tiles[0] > 0:
                    k = tissue_bin[tissue]
                    if k == -2:  # one square millimetre per tile
                        k = wp.min(int(p[1]), tiles[1] - 1) * tiles[0] + wp.min(
                            int(p[0]), tiles[0] - 1
                        )
                    if k >= 0:
                        wp.atomic_add(regions, k, wp.int64(loss))
            weight -= loss
            if weight == 0:
                break
        state, rand_a = _draw(state)
        state, rand_b = _draw(state)
        u = _scatter(u, tissue, m, rand_a, rand_b, voids)
    # Return long active paths in adjacent lanes on the next launch.
    # Never re-seed, rescore or duplicate their incident weights.
    if outcome == 3 and weight > 0 and carry.shape[0] > 0:
        rest = _Packet()
        rest.p = p
        rest.u = u
        rest.state = state
        rest.weight = weight
        rest.index = i
        carry[wp.atomic_add(left, slot, 1)] = rest
        return
    if outcome == 0 and pixels[0] > 0:
        px = wp.clamp(int(p[0] * float(pixels[0]) / width[0]), 0, pixels[0] - 1)
        py = wp.clamp(int(p[1] * float(pixels[1]) / width[1]), 0, pixels[1] - 1)
        wp.atomic_add(surface, py * pixels[0] + px, wp.int64(weight))
    if weight > 0:
        wp.atomic_add(escaped, (i % batches) * BINS + outcome, wp.int64(weight))
    # Diffuse imaging needs one terminal absorption tally per photon
    # rather than writes to all visited heat cells. Flood has no splitting.
    if half_space != 0 or flood == 2:
        wp.atomic_add(deposit, 0, wp.int64(QUANTA - weight))


@dataclass
class Light:
    """Each simulated packet has the same energy. Arrays use z,y,x order."""

    incident_j: float
    specular_j: float
    quanta: object
    shape: tuple[int, int, int]
    quantum_j: float
    exits: np.ndarray
    rays: int
    reflected_j: np.ndarray | None
    pixels_mm: tuple[float, float] | None
    epidermis_j: np.ndarray | None
    vessel_j: np.ndarray | None

    outside_rays: np.ndarray
    resolved: object | None = None
    incident_map_j: np.ndarray | None = None
    deep_quanta: int = 0

    @property
    def deep_absorbed_j(self):
        """Absorption beyond the thermal domain. Probe-only shots pool all absorption."""
        return self.deep_quanta * self.quantum_j

    @property
    def outside_j(self):
        """Portion of the commanded spot that did not hit the patch."""
        return self.incident_j * (int(self.outside_rays.sum()) / self.rays)

    @property
    def specular_map_j(self):
        if self.incident_map_j is None:
            return None
        if not self.specular_j:
            return np.zeros_like(self.incident_map_j)
        return self.incident_map_j * (
            self.specular_j / (self.incident_j - self.outside_j)
        )

    @property
    def top_j(self):
        """Total light leaving the top. reflected_j alone is diffuse."""
        if self.reflected_j is None:
            return None
        return self.reflected_j + self.specular_map_j

    @property
    def absorbed_j(self):
        """Absorption passed to the heat solver, excluding the optical extension."""
        inside = self.rays - int(self.outside_rays.sum())
        return (
            inside * QUANTA - int(self.exits.sum()) - self.deep_quanta
        ) * self.quantum_j

    @property
    def dose_j(self):
        return self.quanta.numpy().reshape(self.shape) * self.quantum_j

    def fractions(self):
        """Mean exit fractions and SEM from equal-size photon batches."""
        e = self.exits * (len(self.exits) * self.quantum_j / self.incident_j)
        missed = self.outside_rays * (len(self.exits) / self.rays)
        result = {
            "specular": self.specular_j / self.incident_j,
            "outside": float(missed.mean()),
            "outside_se": float(missed.std(ddof=1) / math.sqrt(len(missed))),
        }
        for i, key in enumerate(("diffuse", "transmitted", "side")):
            result[key] = float(e[:, i].mean())
            result[key + "_se"] = float(e[:, i].std(ddof=1) / math.sqrt(len(e)))
        result["total_reflection"] = result["specular"] + result["diffuse"]
        emitted = int(self.exits.sum())
        absorbed = int(self.quanta.numpy().sum(dtype=np.int64))
        if self.deep_quanta:
            result["deep_absorbed"] = self.deep_absorbed_j / self.incident_j
            absorbed += self.deep_quanta
        if absorbed + emitted != (self.rays - int(self.outside_rays.sum())) * QUANTA:
            raise ArithmeticError("Photon ledger is incomplete")
        result["absorbed"] = absorbed * self.quantum_j / self.incident_j
        result["error"] = (
            abs(
                (absorbed + emitted) * self.quantum_j
                + self.specular_j
                + self.outside_j
                - self.incident_j
            )
            / self.incident_j
        )
        return result


def packet_counts(rays, batches, seed):
    """Validate discrete launch parameters before starting a timed spray."""
    if not all(
        isinstance(x, (int, np.integer)) and not isinstance(x, bool)
        for x in (rays, batches, seed)
    ):
        raise ValueError("Ray count, batch count and seed must be integers")
    if not (2 <= batches <= rays < 2**31 and rays % batches == 0 and 0 <= seed < 2**31):
        raise ValueError("Use complete batches and a 31-bit seed")
    return int(rays), int(batches), int(seed)


class Transport:
    """Constant index inside. In planar mode each row is an infinite sheet.

    Finite samples use open or reflecting lateral walls. The bottom is
    index matched unless an exterior index is specified. A half-space has a
    single material with no artificial deep surface.
    """

    def __init__(
        self,
        labels,
        pitch_mm,
        optical,
        *,
        index=1.37,
        bottom=None,
        plane=False,
        half_space=False,
        device="cuda:0",
        aggregate_xy=1,
        counts_z=None,
        regions=None,
        extension=None,
    ):
        v = np.asarray(labels)
        h = np.broadcast_to(np.asarray(pitch_mm, float), (3,))
        self.width = np.array(v.shape[::-1]) * h if v.ndim == 3 else h

        if not (
            v.ndim == 3
            and v.size
            and v.size < 2**31
            and v.dtype.kind in "iu"
            and 0 <= v.min()
            and v.max() < len(optical) <= 65536
            and np.all((h > 0) & np.isfinite(h))
            and 1 <= index < math.inf
            and (bottom is None or 1 <= bottom < math.inf)
            and (not plane or v.shape[1:] == (1, 1))
            and (not half_space or (plane and v.size == 1))
        ):
            raise ValueError("Invalid optical grid")
        if half_space and optical[int(v.item())].absorption_cm == 0:
            raise ValueError("The half-space benchmark needs absorption")
        self.optical_depth_mm = float(self.width[2])
        self.substrate = -1
        if extension is not None:
            depth, tag = extension
            if (
                half_space
                or not self.optical_depth_mm <= depth < math.inf
                or not isinstance(tag, (int, np.integer))
                or not 0 <= tag < len(optical)
            ):
                raise ValueError("Expected a deeper optical bottom and a valid label")
            self.optical_depth_mm = float(depth)
            self.substrate = int(tag)
        self.shape = v.shape
        nz, ny, nx = self.shape
        self.bins = (0, 0)
        codes = []
        self.n_regions = 0
        if regions is not None:
            # -1 none, -2 epidermis, non-negative vessel segment ID
            q = np.asarray(regions)
            if (
                plane
                or q.shape != (len(optical),)
                or q.dtype.kind != "i"
                or q.min() < -2
            ):
                raise ValueError("Invalid regional labels")
            tx, ty = np.ceil(self.width[:2] - 1e-10).astype(int)
            self.bins = (int(tx), int(ty))
            self.n_regions = tx * ty + max(int(q.max()) + 1, 0)
            codes = np.where(q < 0, q, q + tx * ty)
        self.region_codes = wp.empty(0, dtype=int, device=device)
        if counts_z is None:
            counts_z = np.ones(nz, dtype=int)
        counts_z = np.asarray(counts_z)
        f = aggregate_xy
        if not (
            isinstance(f, int)
            and f >= 1
            and ny % f == 0
            and nx % f == 0
            and counts_z.ndim == 1
            and counts_z.dtype.kind in "iu"
            and counts_z.min() >= 1
            and counts_z.sum() == nz
        ):
            raise ValueError("Heat cells must partition the optical grid")
        self.scored_shape = (len(counts_z), ny // f, nx // f)
        self.heat = wp.vec3i(0 if self.scored_shape == v.shape else nx // f, ny // f, f)
        self.parent_z = wp.array(
            np.repeat(np.arange(len(counts_z), dtype=np.int32), counts_z),
            dtype=int,
            device=device,
        )
        self._compact = wp.get_device(device).is_cuda
        self._depth_slope = 0.6 if extension is not None else 0.0
        self.nest = None
        self.index = index
        self.plane = plane
        self.half_space = half_space
        self.device = device
        self.labels = wp.array(
            v.astype(np.uint16, copy=False).ravel(), dtype=wp.uint16, device=device
        )
        self.regional = codes
        self.palette(optical)
        self.eta = wp.vec2(index, index / (bottom or index))

    # Regroup long paths to keep GPU lanes occupied. A resumed packet
    # retains its initial batch, its RNG state and all remaining weight.
    # Small queues and CPU jobs run to completion in a single launch.
    _minimum_queue = 1 << 15
    _launches_per_read = 16

    def palette(self, optical, levels=1, *, voids=None):
        """Update optical coefficients. All optical states share the same anatomy."""
        self.voids = _Voids()
        if voids is not None and voids.scattering_cm > 0.0:
            if len(optical) > 32768:
                raise ValueError("Too many optical states with voids")
            self.voids.start = len(optical)
            self.voids.mu = wp.array(voids.quantiles, dtype=float, device=self.device)
            optical = [
                *optical,
                *(
                    Optical(k.absorption_cm, k.scattering_cm + voids.scattering_cm, k.g)
                    for k in optical
                ),
            ]
            levels *= 2
        else:
            self.voids.start = 65536
            self.voids.mu = wp.empty(0, dtype=float, device=self.device)
        major = max(k.absorption_cm + k.scattering_cm for k in optical)
        self.scale = 10.0 / major if major else 0.0
        m = max(major, 1e-30)
        self.voids.rate = voids.scattering_cm / m if voids is not None else 0.0
        c = []
        for k in optical:
            total = k.absorption_cm + k.scattering_cm
            c.append(
                (
                    k.absorption_cm / m,
                    total / m,
                    k.g,
                    k.absorption_cm / total if total else 0.0,
                )
            )
        c = np.asarray(c, np.float32)
        self.coeff = wp.array(c, dtype=wp.vec4, device=self.device)
        self._deep_rate = c[self.substrate, 1] if self.substrate >= 0 else 0.0
        # Observation pairs can share one collision process. Bound all
        # thermal states of each material without changing its actual rates.
        self._ceiling = self.coeff
        if levels > 1:
            upper = c.copy().reshape(levels, -1, 4)
            upper[..., 1] = upper[..., 1].max(axis=0)
            self._ceiling = wp.array(
                upper.reshape(-1, 4), dtype=wp.vec4, device=self.device
            )
        if len(self.regional):
            if len(optical) != levels * len(self.regional):
                raise ValueError("Optical palette does not match region IDs")
            self.region_codes = wp.array(
                np.tile(self.regional, levels).astype(np.int32),
                dtype=int,
                device=self.device,
            )

    def shoot(
        self,
        beam,
        rays=1 << 20,
        *,
        seed=96,
        batches=32,
        flood=False,
        branches=(),
        surface_only=False,
        paired=False,
        sides="open",
    ):
        """Return joules, including an exit map for every finite sample.

        Flood uses normal unit irradiance integrated for one second over
        the full top (1 J/cm²). The specular term is spatially constant.
        With surface_only, dose_j is a single total, not a thermal input.
        """
        if surface_only and not flood:
            raise ValueError("Surface-only tally requires flood illumination")
        if flood:
            if self.plane:
                raise ValueError("Flood illumination needs a finite surface")
            beam = Beam(1.0, 1.0)
        joules = math.prod(self.width[:2]) / 100 if flood else beam.energy_j
        rays, batches, seed = packet_counts(rays, batches, seed)
        specular, u = entry(beam, self.index)
        a, b = beam.ellipse_mm
        if sides not in ("open", "mirror"):
            raise ValueError("Unknown side boundary")
        center = self.width[:2] / 2 + beam.center_mm
        px, py = (
            (0, 0)
            if self.plane
            else (int(math.ceil(s / 0.05 - 1e-10)) for s in self.width[:2])
        )
        surface = wp.zeros(px * py, dtype=wp.int64, device=self.device)
        entry_map = wp.zeros(px * py, dtype=int, device=self.device)
        region_count = 0 if surface_only else self.n_regions
        scored_shape = (1, 1, 1) if surface_only else self.scored_shape
        regions = wp.zeros(int(region_count), dtype=wp.int64, device=self.device)
        dose = wp.zeros(math.prod(scored_shape), dtype=wp.int64, device=self.device)
        exits = wp.zeros(batches * BINS, dtype=wp.int64, device=self.device)
        nz, ny, nx = self.shape
        cached = not self.plane and nx % 8 == 0 and ny % 8 == 0
        tiny = wp.empty(
            self.labels.size // 64 if cached else 0, dtype=wp.uint16, device=self.device
        )
        zones = wp.vec3(1.0e30, 1.0, 1.0)
        if cached:
            extinction = wp.zeros(nz, dtype=float, device=self.device)
            wp.launch(
                _tiles,
                dim=tiny.size,
                inputs=[
                    nx,
                    ny,
                    self.labels,
                    self._ceiling if paired else self.coeff,
                    tiny,
                    extinction,
                ],
                device=self.device,
                record_tape=False,
            )
            # Two exact upper bounds. Use the partition which minimises
            # proposed collisions for a normally incident straight ray.
            if nz > 1 and self.scale > 0:
                rates = np.maximum(extinction.numpy(), 1e-5)
                rates[-1] = max(rates[-1], self._deep_rate)
                up = np.maximum.accumulate(rates)[:-1]
                down = np.maximum.accumulate(rates[::-1])[-2::-1]
                z = np.arange(1, nz)
                optical_nz = nz * self.optical_depth_mm / self.width[2]
                ix = int(np.argmin(up * z + down * (optical_nz - z)))
                if up[ix] != down[ix]:
                    zones = wp.vec3(self.width[2] * (ix + 1) / nz, up[ix], down[ix])
        decay = wp.vec2(1.0 / zones[1], 1.0 / zones[2])
        if len(branches) > 16 or (
            len(branches) > 0
            and (
                flood
                or self.plane
                or not np.isfinite(branches).all()
                or np.min(np.diff([0.0, *branches])) <= 0
            )
        ):
            raise ValueError(
                "Splitting requires increasing positive radii and a finite beam"
            )
        corner, span = (self.nest if not surface_only else None) or (
            (0, 0, 0),
            (0, 0, 0),
        )
        resolved = wp.zeros(math.prod(span), dtype=wp.int64, device=self.device)
        args = [
            self.labels,
            self.coeff,
            self.scale,
            self.voids,
            wp.vec3(*self.width),
            self.optical_depth_mm,
            self.substrate,
            wp.vec3i(*self.shape[::-1]),
            0 if self.plane else (2 if sides == "mirror" else 1),
            int(self.half_space),
            self.eta,
            wp.vec2(*center),
            wp.vec2(*a),
            wp.vec2(*b),
            wp.vec3(*u),
            seed,
            batches,
            dose,
            exits,
            self.parent_z,
            self.heat,
            wp.vec3i(*corner),
            wp.vec3i(*span),
            resolved,
            surface,
            entry_map,
            wp.vec2i(px, py),
            self.region_codes,
            regions,
            wp.vec2i(*self.bins),
            2 if surface_only else int(bool(flood)),
        ]
        alive = rays
        packets = wp.empty(0, dtype=_Packet, device=self.device)
        number = wp.zeros(1, dtype=int, device=self.device)
        pop = []
        left = wp.empty(self._launches_per_read, dtype=int, device=self.device)
        empty = wp.empty(0, dtype=_Packet, device=self.device)
        compact = self._compact
        # The wide-beam halo makes several passes through this queue.
        # Keeping paths in registers for longer avoids storing a packet
        # every 12 collisions. No draw or split depends on the chunk.
        chunk = 8 if flood else (40 if len(branches) else 12)
        # A split is optional variance reduction. Bound live storage by
        # one primary queue. If doubling would exceed that budget, resume
        # the *entire* queue unchanged, retaining weights, RNG and indices.
        # The decision uses a count, never nondeterministic GPU queue order.
        resume = False
        stage = 0
        for radius in (*branches, 0.0):
            pop.append(alive)
            survivors = wp.empty(
                alive if radius > 0 else 0, dtype=_Packet, device=self.device
            )
            number.zero_()
            pending = alive
            depth = 0
            slot = 0
            while pending:
                # Very small queues no longer pay for the device read.
                steps = (
                    min(chunk, LIMIT - depth)
                    if compact and pending >= self._minimum_queue
                    else LIMIT - depth
                )
                again = depth + steps < LIMIT
                carry = (
                    wp.empty(pending, dtype=_Packet, device=self.device)
                    if again
                    else empty
                )
                if again and slot == 0:
                    left.zero_()
                wp.launch(
                    _follow,
                    dim=pending,
                    inputs=[
                        *args,
                        tiny,
                        int(cached),
                        zones,
                        decay,
                        radius,
                        self._depth_slope,
                        stage,
                        packets,
                        survivors,
                        number,
                        int(resume or depth > 0),
                        steps,
                        carry,
                        left,
                        slot,
                    ],
                    device=self.device,
                    record_tape=False,
                )
                if not again:
                    break
                depth += steps
                packets = carry
                slot += 1
                if slot == self._launches_per_read:
                    pending = int(left.numpy()[slot - 1])
                    slot = 0
            if not radius:
                break
            alive = number.numpy()[0].item()
            if not alive:
                break
            resume = 2 * alive > rays
            if not resume:
                alive *= 2
                stage += 1
            packets = survivors
        self.population = pop
        self.split_count = stage
        tally = exits.numpy().reshape(batches, BINS)
        missed = tally[:, 4].copy()
        on_patch = rays - int(missed.sum())
        lost = tally[:, :4].copy()
        if lost[:, 3].any():
            raise ArithmeticError("Photon walk reached its step limit")
        unit = joules * (1 - specular) / (rays * QUANTA)
        raster = pixel = epidermis = vessel = incident = None
        if px:
            launched = entry_map.numpy().reshape(py, px)
            if launched.sum() != on_patch:
                raise ArithmeticError("Entry map is incomplete")
            incident = launched * (joules / rays)
            raster = surface.numpy().reshape(py, px)
            if raster.sum() != lost[:, 0].sum():
                raise ArithmeticError("Exit map is incomplete")
            raster = raster * unit
            pixel = (self.width[0] / px, self.width[1] / py)
        if region_count:
            tx, ty = self.bins
            energy = regions.numpy() * unit
            epidermis = energy[: tx * ty].reshape(ty, tx)
            vessel = energy[tx * ty :]
        return Light(
            joules,
            joules * specular * (on_patch / rays),
            dose,
            scored_shape,
            unit,
            lost,
            rays,
            raster,
            pixel,
            epidermis,
            vessel,
            missed,
            resolved if self.nest and not surface_only else None,
            incident,
            int(tally[:, 5].sum()),
        )


def slab(optical, thickness_mm, *, index=1.0, rays=1 << 20, seed=96, device="cuda:0"):
    grid = Transport(
        np.zeros((1, 1, 1), np.uint8),
        1.0 if thickness_mm is None else thickness_mm,
        [optical],
        index=index,
        bottom=1.0,
        plane=True,
        half_space=thickness_mm is None,
        device=device,
    )
    return grid.shoot(Beam(1.0, 1.0), rays, seed=seed).fractions()
