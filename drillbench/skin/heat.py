"""Transient finite volumes on a stack of possibly unequal z layers.

The mechanical bench's bioheat uses a single pitch and a fixed list of
materials. Here a heat cell contains an integer number of optical cells.
Each face still has *one* conductance and the exposed surface includes
the resistance of half a cell. Sides and bottom are insulated. Peak and
damage integrals survive reillumination. When a boiling point is supplied,
local latent energy is reversible. There is no vapour transport.
"""

from dataclasses import dataclass
import math

import numpy as np
from ..engine import wp
from .materials import SKIN, WALL

wp.set_module_options({"enable_backward": False})


@dataclass(frozen=True)
class Boundary:
    """Signed transfer into the environment: h (W/m²/K), bath (°C)."""

    h: float
    bath_c: float

    def __post_init__(self):
        if not (0 <= self.h <= math.inf and -273.15 < self.bath_c < math.inf):
            raise ValueError("Invalid surface boundary")


AIR = Boundary(10, 25)
SPRAY = Boundary(4000, -50)
POOL = Boundary(3000, -26)
INSULATED = Boundary(0, 25)

# J/kg at 100 °C (NISTIR 5078, table 1). The superheat comparisons
# change only the onset temperature, holding all material data fixed.
LATENT_J_KG = 2256400.0


def _group(a, factor, nz):
    """Sum an array by disjoint integer blocks, preserving z,y,x order."""
    if factor > 1:
        n, y, x = a.shape
        a = a.reshape(n, y // factor, factor, x // factor, factor).sum(axis=(2, 4))
    if len(nz) != len(a):
        a = np.add.reduceat(a, np.cumsum(nz) - nz, axis=0)
    return a


def _faces(k, c, pitch_mm, heights_mm):
    """As in bioheat, two half-cell resistances in series, SI units."""
    xy = pitch_mm * 1e-3
    z = np.asarray(heights_mm, dtype=np.float64)[:, None, None] * 1e-3
    volume = xy * xy * z
    cap = (volume * c).astype(np.float32)
    inverse = 1.0 / k
    conduct = np.zeros((*cap.shape, 4), np.float32)
    for axis in (1, 2):
        along = np.moveaxis(inverse, axis, 0)
        np.moveaxis(conduct[..., 2 - axis], axis, 0)[:-1] = (
            2 * z[:, 0] / (along[:-1] + along[1:])
        )
    conduct[:-1, :, :, 2] = 2 * xy**2 / (z[:-1] * inverse[:-1] + z[1:] * inverse[1:])
    conduct[..., 3] = 1.0 / cap
    loss = conduct[..., :3].sum(axis=3)
    for axis in (0, 1, 2):
        np.moveaxis(loss, axis, 0)[1:] += np.moveaxis(conduct[..., 2 - axis], axis, 0)[
            :-1
        ]
    # Even a Dirichlet surface cannot draw faster than this half-cell.
    limit = 2 * xy**2 * k[0] / z[0]
    loss[0] += limit
    dt = 0.94 / float((loss / cap).max())
    return conduct, cap, dt


@dataclass
class Mesh:
    """Isotropic material properties in SI, millimetre coordinates."""

    k: np.ndarray
    c: np.ndarray
    pitch_mm: float
    dz_mm: np.ndarray
    water_kg_m3: np.ndarray | None = None
    flow_per_s: np.ndarray | None = None  # share of its heat that blood replaces
    deep: int = 0  # layers below the patch, where no light is followed

    @property
    def shape(self):
        return self.k.shape

    @classmethod
    def uniform(cls, material, shape, pitch_mm, dz_mm=None):
        k = np.full(shape, material.k, np.float32)
        c = np.full(shape, material.capacity, np.float32)
        return cls(
            k,
            c,
            pitch_mm,
            np.full(shape[0], dz_mm if dz_mm else pitch_mm),
            np.full(shape, material.water_kg_m3, np.float32),
        )

    @classmethod
    def from_patch(cls, patch, scale, counts_z, flow_per_s=None):
        q = patch.labels

        # Process in z bands to avoid a temporary array the size of a
        # complete, fine optical mesh times the number of properties.
        def mix(values):
            out = np.empty(
                (len(counts_z), q.shape[1] // scale, q.shape[2] // scale), np.float32
            )
            z = 0
            for i, n in enumerate(counts_z):
                out[i] = _group(values[q[z : z + n]], scale, np.array([n]))[0] / (
                    n * scale**2
                )
                z += n
            return out

        k = mix(np.array([m.thermal.k for m in patch.tags], np.float32))
        c = mix(np.array([m.thermal.capacity for m in patch.tags], np.float32))
        water = mix(np.array([m.thermal.water_kg_m3 for m in patch.tags], np.float32))
        flow = None
        if flow_per_s:
            rates = [flow_per_s.get(m.name, 0.0) for m in patch.tags]
            flow = mix(np.array(rates, np.float32))
        return cls(k, c, patch.xy * scale, np.array(counts_z) * patch.dz, water, flow)

    def deepen(self, depth_mm, growth):
        """Go on with the lowest layer, in cells that grow with depth."""
        below = depth_mm - float(self.dz_mm.sum())
        if below <= 0:
            return self
        sizes = [self.dz_mm[-1] * growth]
        while sum(sizes) < below:
            sizes.append(sizes[-1] * growth)
        n = len(sizes)
        more = np.array(sizes) * (below / sum(sizes))

        def extend(a):
            return None if a is None else np.concatenate([a, np.repeat(a[-1:], n, 0)])

        return Mesh(
            extend(self.k),
            extend(self.c),
            self.pitch_mm,
            np.r_[self.dz_mm, more],
            extend(self.water_kg_m3),
            extend(self.flow_per_s),
            self.deep + n,
        )

    def coarsen(self, factor, counts):
        dz = self.dz_mm[:, None, None]
        dz2 = np.add.reduceat(self.dz_mm, np.cumsum(counts) - counts)

        def merge(a):
            return (
                _group(a * dz, factor, counts) / (factor**2 * dz2[:, None, None])
            ).astype(np.float32)

        water = None if self.water_kg_m3 is None else merge(self.water_kg_m3)
        flow = None if self.flow_per_s is None else merge(self.flow_per_s)
        return Mesh(
            merge(self.k), merge(self.c), self.pitch_mm * factor, dz2, water, flow
        )


@wp.struct
class Junction:
    # Extra faces only at the boundary of a fine patch. Each face is
    # represented in both directions with exactly the same conductance.
    row: wp.array(dtype=int)
    col: wp.array(dtype=int)
    g: wp.array(dtype=float)
    uniform: wp.array(dtype=wp.uint8)
    common: wp.vec4


@wp.struct
class Phase:
    # Temperatures are relative to the initial temperature. Latent heat
    # is stored in equivalent kelvins, to avoid a conversion each step.
    limit: float
    available: wp.array(dtype=float)
    # Current and highest latent heat in this cell. Peak survives cooling.
    vapor: wp.array(dtype=wp.vec2)


@wp.kernel
def _saturated(t: wp.array(dtype=float), limit: float, found: wp.array(dtype=int)):
    if t[wp.tid()] >= limit:
        wp.atomic_max(found, 0, 1)


@wp.struct
class Rates:
    first: wp.vec4
    second: wp.vec4
    power: wp.vec2


@wp.func
def _damage_rate(kelvin: float, coeff: wp.vec4, p: float):
    a = coeff[0] - coeff[1] / kelvin
    if p > 0.0:
        b = coeff[2] - coeff[3] / kelvin
        # log-sum-exp avoids the enormous long-process rates at high T.
        a = wp.min(a, b) - wp.log(1.0 + wp.exp(-p * wp.abs(a - b))) / p
    return wp.exp(wp.min(65.0, a))


@wp.kernel
def _step(
    n: int,
    plane: int,
    total: int,
    dt: float,
    offset: float,
    material: wp.array(dtype=wp.vec4),
    temp: wp.array(dtype=float),
    top: wp.array2d(dtype=wp.vec2),
    emission: wp.array(dtype=wp.int64),
    rate: float,
    kinetic: Rates,
    phase: Phase,
    integrate: int,
    result: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    transfer: wp.array(dtype=wp.vec3),
    junction: Junction,
    other_temperatures: wp.array(dtype=float),
    cells: wp.array(dtype=int),
):
    i = wp.tid()
    if cells.shape[0] > 0:
        i = cells[i]
    center = temp[i]
    # The regular interior has the same conductance on both sides.
    # Read a byte instead of four vectors when all seven entries agree.
    m = junction.common
    back = wp.vec3(m[0], m[1], m[2])
    if junction.uniform.shape[0] == 0 or int(junction.uniform[i]) == 0:
        m = material[i]
        if i >= 1:
            back[0] = material[i - 1][0]
        if i >= n:
            back[1] = material[i - n][1]
        if i >= plane:
            back[2] = material[i - plane][2]
    watts = float(0.0)
    # The nonexistent links on + faces have zero conductance. Making
    # the in-plane offsets contiguous avoids a modulo in the inner loop.
    if i >= 1:
        watts += back[0] * (temp[i - 1] - center)
    if i >= n:
        watts += back[1] * (temp[i - n] - center)
    if i >= plane:
        watts += back[2] * (temp[i - plane] - center)
    else:
        # Air, active spray and old pools can share one surface cell.
        # Keep their energy ledgers separate even on a fractional rim.
        q = transfer[i]
        for channel in range(3):
            b = top[i, channel]
            sink = b[0] * center + b[1]
            watts -= sink
            q[channel] += dt * sink
        transfer[i] = q
    if i + 1 < total:
        watts += m[0] * (temp[i + 1] - center)
    if i + n < total:
        watts += m[1] * (temp[i + n] - center)
    if i + plane < total:
        watts += m[2] * (temp[i + plane] - center)
    if rate > 0.0:
        watts += rate * float(emission[i])
    inverse = m[3]
    if inverse < 0.0:
        inverse = -inverse
        for j in range(junction.row[i], junction.row[i + 1]):
            watts += junction.g[j] * (other_temperatures[junction.col[j]] - center)
    new = center + dt * inverse * watts
    if center >= phase.limit or new >= phase.limit:
        # Only sensible temperature drives conduction. A cell can go
        # above saturation only after spending its full water inventory.
        # Subtract the baseline before adding very small energy increments.
        prior = phase.vapor[i]
        excess = (center - phase.limit) + prior[0] + dt * inverse * watts
        latent = wp.clamp(excess, 0.0, phase.available[i])
        phase.vapor[i] = wp.vec2(latent, wp.max(prior[1], latent))
        new = phase.limit + (excess - latent)
    result[i] = new
    if integrate != 0:
        h = history[i]
        h[0] = wp.max(h[0], new)
        h[1] = wp.min(h[1], new)
        kelvin = wp.max(1.0, offset + 273.15 + 0.5 * (new + center))
        # Clip the log rate only far beyond the boiling point. No heat
        # is removed by this saturation of the damage diagnostic.
        h[2] += dt * _damage_rate(kelvin, kinetic.first, kinetic.power[0])
        h[3] += dt * _damage_rate(kelvin, kinetic.second, kinetic.power[1])
        history[i] = h


@wp.kernel
def _perfuse(
    plane: int,
    layers: int,
    dt: float,
    limit: float,
    flow: wp.array(dtype=float),
    material: wp.array(dtype=wp.vec4),
    temp: wp.array(dtype=float),
    given: wp.array(dtype=float),
):
    """Blood as warm as at the start takes the place of some that is not.

    One thread for each column, so that the sum does not depend on their order.
    """
    i = wp.tid()
    joules = float(0.0)
    for z in range(layers):
        j = z * plane + i
        if temp[j] < limit:
            change = -temp[j] * (1.0 - wp.exp(-flow[j] * dt))
            temp[j] += change
            joules += change / wp.abs(material[j][3])
    given[i] += joules


class Heat:
    """Temperatures stored as deviations so a constant bath is stationary."""

    def __init__(
        self,
        mesh,
        *,
        initial_c=33.0,
        device="cuda:0",
        laws=(SKIN, WALL),
        step_s=None,
        boiling_c=None,
    ):
        if not (
            mesh.k.shape == mesh.c.shape
            and mesh.k.ndim == 3
            and np.isfinite(mesh.k).all()
            and np.isfinite(mesh.c).all()
            and mesh.k.min() > 0
            and mesh.c.min() > 0
            and 0 < mesh.pitch_mm < math.inf
            and np.shape(mesh.dz_mm) == (len(mesh.k),)
            and np.all(np.isfinite(mesh.dz_mm) & (mesh.dz_mm > 0))
            and -273.15 < initial_c < math.inf
            and (boiling_c is None or initial_c <= boiling_c < math.inf)
            and (
                mesh.water_kg_m3 is None
                or (
                    mesh.water_kg_m3.shape == mesh.k.shape
                    and np.isfinite(mesh.water_kg_m3).all()
                    and mesh.water_kg_m3.min() >= 0
                )
            )
            and (step_s is None or 0 < step_s < math.inf)
        ):
            raise ValueError("Invalid heat mesh or temperature")
        self.initial_c = initial_c
        self.device = device
        self.mesh = mesh
        self.size = mesh.k.size
        self.laws = laws
        (a, p), (b, q) = (law.parameters for law in laws)
        self.kinetic = Rates()
        self.kinetic.first = wp.vec4(*a)
        self.kinetic.second = wp.vec4(*b)
        self.kinetic.power = wp.vec2(p, q)
        links, self.cap, bound = _faces(mesh.k, mesh.c, mesh.pitch_mm, mesh.dz_mm)
        self.dt = min(step_s or bound, bound)
        self.material = wp.array(links.reshape(-1, 4), dtype=wp.vec4, device=device)
        self.t = wp.zeros(self.size, dtype=float, device=device)
        # Not left empty: a sparse nest never writes to some of its cells, and a face
        # without conductance still multiplies what is behind it.
        self.next = wp.zeros_like(self.t)
        self.history = wp.zeros(self.size, dtype=wp.vec4, device=device)
        self.boiling_c = boiling_c
        self.phase = Phase()
        self.phase.limit = (
            math.inf if boiling_c is None else float(boiling_c - initial_c)
        )
        if boiling_c is not None and mesh.water_kg_m3 is not None:
            available = mesh.water_kg_m3 * LATENT_J_KG / mesh.c
            self.phase.available = wp.array(
                available.ravel(), dtype=float, device=device
            )
        else:
            self.phase.available = wp.zeros(
                self.size if boiling_c is not None else 0, dtype=float, device=device
            )
        self.phase.vapor = wp.zeros(
            self.size if boiling_c is not None else 0, dtype=wp.vec2, device=device
        )
        self._hot = wp.zeros(1, dtype=int, device=device)
        self.nxy = math.prod(mesh.shape[1:])
        self.transfer = wp.zeros(self.nxy, dtype=wp.vec3, device=device)
        self.dark = wp.zeros(1, dtype=wp.int64, device=device)
        self.elapsed_s = 0.0
        self.steps = 0
        self.top = None
        self.surface_parent = None
        self.origin_j = 0.0
        self.absorbed_j = 0.0
        self.refill_j = 0.0
        self.wall = None
        self.recorder = None
        self._bath_cache = {}
        self.empty = Junction()
        self.all = wp.empty(0, dtype=int, device=device)
        self.flow = self.blood = None
        self._owed_s = 0.0  # that blood has flowed and not yet warmed anything
        if mesh.flow_per_s is not None:
            flow = np.ascontiguousarray(mesh.flow_per_s, np.float32).ravel()
            self.flow = wp.array(flow, dtype=float, device=device)
            self.blood = wp.zeros(self.nxy, dtype=float, device=device)  # J brought

    def reset(self):
        """Return a fixed mesh to its spatially uniform initial state."""
        self.t.zero_()
        self.history.zero_()
        if self.boiling_c is not None:
            self.phase.vapor.zero_()
        self.transfer.zero_()
        self.elapsed_s = 0.0
        self.steps = 0
        self.top = None
        self.surface_parent = None
        self.origin_j = 0.0
        self.absorbed_j = 0.0
        self.refill_j = 0.0
        self._owed_s = 0.0
        if self.blood is not None:
            self.blood.zero_()

    def start(self, temperature_c):
        """Initial condition for thermal tests. No previous exposure."""
        t = np.broadcast_to(temperature_c, self.mesh.shape) - self.initial_c
        if self.steps or not (
            np.isfinite(t).all()
            and np.min(t) > -273.15 - self.initial_c
            and np.max(t) <= self.phase.limit
        ):
            raise ValueError("Not a valid initial condition")
        t = np.asarray(t, np.float32)
        self.t.assign(t.ravel())
        h = np.zeros((self.size, 4), np.float32)
        h[:, 0] = h[:, 1] = t.ravel()
        self.history.assign(h)
        self.origin_j = float(np.sum(t * self.cap, dtype=np.float64))

    def boundary(self, bath, coverage=None, background=AIR, *, channel=0, pools=()):
        """Aggregate the parallel heat fluxes of disjoint surface materials."""
        if coverage is None and not pools and bath in self._bath_cache:
            return self._bath_cache[bath]
        z = self.mesh.dz_mm[0] * 1e-3
        area = (self.mesh.pitch_mm * 1e-3) ** 2
        data = np.zeros((self.nxy, 3, 2), np.float32)
        uncovered = np.ones(self.mesh.shape[1:])

        def add(fraction, medium, slot):
            if not medium.h:
                return
            c = (fraction * area / (z / (2 * self.mesh.k[0]) + 1.0 / medium.h)).ravel()
            data[:, slot, 0] += c
            data[:, slot, 1] += c * (self.initial_c - medium.bath_c)

        films = pools if coverage is None else (*pools, (coverage, bath, channel))
        for f, medium, slot in films:
            if not np.all((np.asarray(f) >= 0) & (f <= uncovered + 1e-10)):
                raise ValueError("Surface fractions must partition each cell")
            add(f, medium, slot)
            uncovered -= f
        add(np.maximum(0.0, uncovered), background if coverage is not None else bath, 0)
        values = wp.array(data, dtype=wp.vec2, device=self.device)
        if not films:
            self._bath_cache[bath] = values
        return values

    def advance(
        self,
        seconds,
        *,
        bath=AIR,
        coverage=None,
        channel=0,
        pools=(),
        light=None,
        parts=1,
        integrate=True,
        fraction=1.0,
        nest=None,
        background=AIR,
        film=None,
    ):
        """Deposit the supplied energy uniformly in time during this interval.

        A `film` of coolant sets the surface itself, before each step.
        """
        if not (
            0 <= seconds < math.inf
            and parts >= 1
            and 0 < fraction <= 1 + 1e-10
            and channel in (0, 1, 2)
        ):
            raise ValueError("Invalid duration, interval count, or boundary channel")
        if seconds == 0:
            if light is not None:
                raise ValueError("Zero-length light pulse")
            return
        bound = self.dt if nest is None else nest.dt
        count = max(math.ceil(seconds / bound), parts)
        dt = seconds / count
        if film is None:
            top = self.boundary(
                bath, coverage, background, channel=channel, pools=pools
            )
        elif coverage is not None or pools:
            raise ValueError("A film covers the whole surface")
        else:
            top = film.top
        self.top = top
        self.surface_parent = None
        emission = self.dark
        rate = 0.0
        if light is not None:
            layers, *plane = light.shape
            if (
                layers + self.mesh.deep,
                *plane,
            ) != self.mesh.shape or light.quanta.device != self.t.device:
                raise ValueError("Heat source and volume grids differ")
            emission = light.quanta
            if self.mesh.deep:
                emission = wp.zeros(self.size, dtype=wp.int64, device=self.device)
                wp.copy(emission, light.quanta, count=light.quanta.size)
            rate = light.quantum_j * fraction / seconds
            self.absorbed_j += fraction * light.absorbed_j
        args = [self.mesh.shape[2], self.nxy, self.size, dt, self.initial_c]
        src = [top, emission, rate, self.kinetic, self.phase, int(integrate)]
        material, edges = self.material, self.empty
        if nest:
            material, edges = nest.exterior
            fine = nest.fine
            extra = fine.dark if light is None else light.resolved
            if extra is None:
                raise ValueError("Missing deposition in the vessel region")
        for _ in range(count):
            if film is not None:
                film.step(dt)
            wp.launch(
                _step,
                dim=self.size,
                inputs=[
                    *args,
                    material,
                    self.t,
                    *src,
                    self.next,
                    self.history,
                    self.transfer,
                    edges,
                    self.t if nest is None else fine.t,
                    self.all,
                ],
                device=self.device,
                record_tape=False,
            )
            if nest:
                wp.launch(
                    _step,
                    dim=nest.size,
                    inputs=[
                        *nest.dims,
                        dt,
                        self.initial_c,
                        nest.interior[0],
                        fine.t,
                        nest.top,
                        extra,
                        rate,
                        self.kinetic,
                        fine.phase,
                        int(integrate),
                        fine.next,
                        fine.history,
                        fine.transfer,
                        nest.interior[1],
                        self.t,
                        nest.live,
                    ],
                    device=self.device,
                    record_tape=False,
                )
                fine.t, fine.next = fine.next, fine.t
            self.t, self.next = self.next, self.t
            if self.wall is not None and integrate:
                self.wall.advance(fine if nest else self, dt)
            if self.recorder is not None:
                self.recorder.step(self, nest, dt)
        if nest:
            nest.restrict()
        self.elapsed_s += seconds
        self.steps += count
        if self.flow is not None:
            self._owed_s += seconds
            if nest is None:
                self._perfuse()

    def _perfuse(self):
        wp.launch(
            _perfuse,
            dim=self.nxy,
            inputs=[
                self.nxy,
                self.mesh.shape[0],
                self._owed_s,
                self.phase.limit,
                self.flow,
                self.material,
                self.t,
                self.blood,
            ],
            device=self.device,
            record_tape=False,
        )
        self._owed_s = 0.0

    def saturated(self):
        """Can averaging now move or condense steam artificially?"""
        if self.boiling_c is None:
            return False
        self._hot.zero_()
        wp.launch(
            _saturated,
            dim=self.size,
            inputs=[self.t, self.phase.limit, self._hot],
            device=self.device,
            record_tape=False,
        )
        return bool(self._hot.numpy()[0])

    def latent_j(self):
        if self.boiling_c is None:
            return 0.0
        current = self.phase.vapor.numpy()[:, 0].reshape(self.mesh.shape)
        return float(np.sum(self.cap * current, dtype=np.float64))

    def temperatures(self):
        return (
            self.t.numpy().reshape(self.mesh.shape).astype(np.float64) + self.initial_c
        )

    def state(self):
        return self.history.numpy().reshape(*self.mesh.shape, 4).copy()

    def balance(self, other=None):
        surface = self.transfer.numpy().sum(axis=0, dtype=np.float64)
        blood = (
            0.0 if self.blood is None else float(self.blood.numpy().sum(dtype=float))
        )
        if other is not None:
            surface += other.transfer.numpy().sum(axis=0, dtype=np.float64)
            if other.blood is not None:
                blood += float(other.blood.numpy().sum(dtype=float))
        final = float(
            np.sum(self.cap * self.t.numpy().reshape(self.mesh.shape), dtype=np.float64)
        )
        latent = self.latent_j()
        defect = final + latent - self.origin_j + float(surface.sum()) - self.absorbed_j
        defect += self.refill_j - blood
        scale = self.absorbed_j or max(
            abs(self.origin_j),
            abs(final),
            abs(latent),
            abs(surface.sum()),
            abs(self.refill_j),
            1e-16,
        )
        return dict(
            absorbed_j=float(self.absorbed_j),
            rise_j=final - self.origin_j,
            latent_j=latent,
            air_j=float(surface[0]),
            spray_j=float(surface[1]),
            pool_j=float(surface[2]),
            refill_j=float(self.refill_j),
            residual_j=float(defect),
            relative=abs(float(defect)) / scale,
            **({} if self.blood is None else dict(blood_j=blood)),
        )


@wp.kernel
def _restrict(
    start: wp.array(dtype=int),
    factor: int,
    nx: int,
    ny: int,
    links: wp.array(dtype=wp.vec4),
    fine: wp.array(dtype=float),
    cold: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    x = i % nx
    y = (i / nx) % ny
    z = i / (nx * ny)
    capacity = float(0.0)
    energy = float(0.0)
    for j in range(start[z], start[z + 1]):
        for b in range(factor):
            for a in range(factor):
                ix = ((j * ny * factor + y * factor + b) * nx + x) * factor + a
                c = 1.0 / links[ix][3]
                capacity += c
                energy += c * fine[ix]
    t = energy / capacity
    cold[i] = t
    history[i] = wp.vec4(t, t, 0.0, 0.0)


@wp.kernel
def _prolong(
    z_parent: wp.array(dtype=int),
    factor: int,
    nx: int,
    ny: int,
    cold: wp.array(dtype=float),
    increment: wp.array(dtype=wp.vec4),
    fine: wp.array(dtype=float),
    old: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    x = i % nx
    y = (i / nx) % ny
    z = i / (nx * ny)
    idx = (z_parent[z] * (ny / factor) + y / factor) * (nx / factor) + x / factor
    a = old[i]
    b = increment[idx]
    fine[i] = cold[idx]
    old[i] = wp.vec4(wp.max(a[0], b[0]), wp.min(a[1], b[1]), a[2] + b[2], a[3] + b[3])


class Cooldown:
    """Restrict by heat capacity, prolong a constant within each parent.

    Always keep the history at the original resolution, adding exposure
    increments from the cool interval only. No laser power on this grid.
    """

    def __init__(self, heat, factor, counts):
        mesh = heat.mesh
        if (
            sum(counts) != mesh.shape[0]
            or min(counts) < 1
            or factor < 1
            or mesh.shape[1] % factor
            or mesh.shape[2] % factor
        ):
            raise ValueError("Invalid late cooling partition")
        self.fine = heat
        self.factor = factor
        counts = np.asarray(counts, np.int32)
        self.heat = Heat(
            mesh.coarsen(factor, counts),
            initial_c=heat.initial_c,
            device=heat.device,
            laws=heat.laws,
        )
        self.levels = wp.array(
            np.r_[0, np.cumsum(counts)].astype(np.int32), dtype=int, device=heat.device
        )
        self.parent = wp.array(
            np.repeat(np.arange(len(counts), dtype=np.int32), counts),
            dtype=int,
            device=heat.device,
        )

    def advance(
        self, seconds, *, bath=AIR, coverage=None, channel=0, background=AIR, pools=()
    ):
        m = self.factor
        coarse = self.heat
        fine = self.fine
        _, ny, nx = coarse.mesh.shape
        # Leave any active phase front on its native mesh. Once
        # condensed, a cold passive boundary cannot recreate it.
        if fine.boiling_c is not None:
            hot_boundary = (
                max(bath.bath_c, background.bath_c, *(p.bath_c for _, p, _ in pools))
                >= fine.boiling_c
            )
            while seconds > 1.0e-13 and (hot_boundary or fine.saturated()):
                step = seconds if hot_boundary else min(seconds, 0.010)
                fine.advance(
                    step,
                    bath=bath,
                    coverage=coverage,
                    channel=channel,
                    pools=pools,
                    background=background,
                )
                seconds -= step
            if seconds <= 1.0e-13:
                return
        wp.launch(
            _restrict,
            dim=coarse.size,
            inputs=[
                self.levels,
                m,
                nx,
                ny,
                fine.material,
                fine.t,
                coarse.t,
                coarse.history,
            ],
            device=fine.device,
            record_tape=False,
        )

        def pool_area(f):
            return (
                np.broadcast_to(f, fine.mesh.shape[1:])
                .reshape(ny, m, nx, m)
                .mean((1, 3))
            )

        coarse.advance(
            seconds,
            bath=bath,
            coverage=pool_area(coverage) if coverage is not None else None,
            channel=channel,
            background=background,
            pools=tuple((pool_area(f), b, c) for f, b, c in pools),
        )
        wp.launch(
            _prolong,
            dim=fine.size,
            inputs=[
                self.parent,
                m,
                nx * m,
                ny * m,
                coarse.t,
                coarse.history,
                fine.t,
                fine.history,
            ],
            device=fine.device,
            record_tape=False,
        )
        fine.surface_parent = coarse
        fine.elapsed_s += seconds

    def balance(self):
        return self.fine.balance(self.heat)
