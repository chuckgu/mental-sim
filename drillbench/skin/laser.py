"""A clock, a patch and a train of optical exposures. No task decisions."""

from dataclasses import dataclass, replace
import math
from itertools import count
from secrets import randbelow

import numpy as np
from ..engine import wp
from .bubbles import Bubbles
from .film import LOOK_S, Coolant
from .heat import AIR, Boundary, Heat, Mesh, Cooldown, Phase
from .materials import SKIN, WALL
from .photons import Light, Optical, entry, packet_counts
from .refinement import Nest
from .region import local_index
from .wall import Wall
from .section import Recorder, Section
from .refill import Components, exchange, past, slot, steam

wp.set_module_options({"enable_backward": False})


# Reserve one disjoint seed range per unseeded frame. Never use the
# treatment RNG or a simulation clock, even when probing a frozen state.
_CAMERA = count(randbelow(1 << 31), 32)


def _counts(dz, limits):
    """Accumulate whole cells, within depth bands of specified resolution."""
    groups = []
    end = np.cumsum(dz)
    base = 0
    for target, width in limits:
        stop = np.searchsorted(end, target + 1e-9, side="right")
        while base < stop:
            n = base
            length = 0.0
            while n < stop and (base == n or length + dz[n] <= width + 1e-9):
                length += dz[n]
                n += 1
            groups.append(n - base)
            base = n
    return np.asarray(groups, np.int32)


def _factor(shape, pitch, width):
    n = max(1, int(width / pitch + 1.0e-6))
    while shape[1] % n or shape[2] % n:
        n -= 1
    return n


@dataclass(frozen=True)
class Resolution:
    """Partition optical cells for heating. None selects every fine cell.

    `sparse` refines only what lies within the margin of a vessel, not the whole box
    around all of them. That is a small part of it, and much faster.
    """

    lateral_mm: float = 0.10
    surface_mm: float = 0.01
    vessel_mm: float = 0.02
    deep_mm: float = 0.10
    fine_depth_mm: float = 0.70
    cooldown_s: float = 0.035
    vessel_margin_mm: float | None = 0.05
    vessel_hold_s: float = 0.025
    sparse: bool = False

    def __post_init__(self):
        if not (
            self.lateral_mm > 0
            and self.surface_mm > 0
            and self.vessel_mm > 0
            and self.deep_mm > 0
            and self.cooldown_s >= 0
            and self.fine_depth_mm >= 0.10
            and (self.vessel_margin_mm is None or self.vessel_margin_mm >= 0)
            and self.vessel_hold_s >= 0
        ):
            raise ValueError("Invalid heat resolution")

    def partition(self, patch):
        scale = _factor(patch.labels.shape, patch.xy, self.lateral_mm)
        depth = max(
            self.fine_depth_mm,
            max(
                (
                    np.max(np.asarray(v.points_mm)[:, 2])
                    + v.diameter_mm / 2
                    + v.wall_mm
                    for v in patch.vessels
                ),
                default=0.0,
            ),
        )
        thin = max(0.10, float(np.max(getattr(patch, "epidermis_mm", 0.0))))
        counts = _counts(
            np.full(len(patch.z), patch.dz),
            [
                (thin, self.surface_mm),
                (max(thin, depth), self.vessel_mm),
                (math.inf, self.deep_mm),
            ],
        )
        return scale, counts


@wp.kernel
def _state(
    n: int,
    ny: int,
    factor: int,
    levels: int,
    ntypes: int,
    z_parent: wp.array(dtype=int),
    kind: wp.array(dtype=int),
    base: wp.array(dtype=wp.uint16),
    history: wp.array(dtype=wp.vec4),
    corner: wp.vec3i,
    span: wp.vec3i,
    inner: wp.array(dtype=wp.vec4),
    pending: int,
    phase: Phase,
    local_phase: Phase,
    parts: Components,
    wet: wp.array(dtype=int),
    changed: wp.array(dtype=wp.uint16),
):
    i = wp.tid()
    j = int(base[i])
    k = kind[j]
    level = int(0)
    if k >= 0 or wet[j] != 0:
        x = (i % n) / factor
        y = ((i / n) % ny) / factor
        z = z_parent[i / (n * ny)]
        index = (z * (ny / factor) + y) * (n / factor) + x
        part = slot(parts, index, i)
        sub = int(-1)
        if span[0] > 0:
            sub = local_index(i % n, (i / n) % ny, i / (n * ny), corner, span)
        if k >= 0:
            omega = history[index][k]
            if part >= 0:
                omega = past(parts, part, history[index])[k]
            if sub >= 0:
                omega = inner[sub][k]
                if pending != 0:  # Nothing, if the cell itself is up to date
                    omega += history[index][k]
            level = int((1.0 - wp.exp(-omega)) * float(levels - 1) + 0.5)
        if wet[j] != 0:
            # Peak local latent heat is persistent even after condensation.
            boiled = phase.vapor[index][1]
            if part >= 0:
                boiled = steam(parts, part, phase.vapor[index])[1]
            if sub >= 0:  # A refined parent has no peak of its own
                boiled = wp.max(local_phase.vapor[sub][1], boiled)
            if boiled > 0.0:
                level += levels
    changed[i] = wp.uint16(j + level * ntypes)


def _palette(tags, nm, levels):
    cold = [t.at(nm) for t in tags]
    if levels == 1:
        return cold
    hot = [t.at(nm, True) for t in tags]
    return [
        Optical(
            a.absorption_cm * (1 - u) + b.absorption_cm * u,
            a.scattering_cm * (1 - u) + b.scattering_cm * u,
            a.g,
        )
        for u in np.linspace(0.0, 1.0, levels)
        for a, b in zip(cold, hot)
    ]


@dataclass(frozen=True)
class Pulse:
    start_s: float
    stop_s: float
    wavelength_nm: int
    light: Light
    section: Section | None = None


class Laser:
    """Times for wait and output are seconds. Inputs ending in _ms use ms.

    fire() advances through the exposure only. wait() can be called for a
    fraction of a second or a long cooling gap. Both retain exposure history.
    The light field is frozen within each pulse, updated between pulses.
    boiling_c=None selects the linear thermal control. bubbles=None keeps
    latent heat but switches off optical memory from residual voids.
    With a `film` the coolant lasts as long as its liquid does, not for the
    fixed time of a Spray. A `body` lies below the patch and warms it again.
    """

    def __init__(
        self,
        patch,
        *,
        wavelength_nm=595,
        device="cuda:0",
        resolution=Resolution(),
        initial_c=33.0,
        rays=6 << 20,
        seed=96,
        air=AIR,
        step_s=None,
        split=True,
        sides="mirror",
        boiling_c=100.0,
        bubbles=Bubbles(),
        film=None,
        body=None,
    ):
        if sides not in ("open", "mirror"):
            raise ValueError("Unknown side boundary")
        self.sides = sides
        self.patch = patch
        self.wavelength_nm = wavelength_nm
        self.device = device
        self.rays, _, self.seed = packet_counts(rays, 32, seed)
        # At rest the body sends what the air takes, and nothing changes.
        self.air = air if body is None else Boundary(air.h, initial_c)
        self.shots = 0
        self.split = split
        self._pools = []
        self._age = 0.0
        self._emitted_at = -math.inf
        self._coarse = None
        self._coarse_at = math.inf
        self.resolution = resolution
        self.factor, self.counts = (
            (1, np.ones(len(patch.z), np.int32))
            if resolution is None
            else resolution.partition(patch)
        )
        self.grid = patch.medium(
            wavelength_nm, device=device, aggregate_xy=self.factor, counts_z=self.counts
        )
        self._native = self.grid.labels
        self._updated = None
        self._last_palette = (wavelength_nm, 1)
        self._last_time = None
        if bubbles is not None and not isinstance(bubbles, Bubbles):
            raise ValueError("Expected a Bubbles specification or None")
        self._bubbles = (
            bubbles
            if boiling_c is not None and bubbles and bubbles.fraction > 0
            else None
        )
        # An explicitly supplied Layer spectrum is a fixed-optics control
        # for both denaturation and voids. It still receives latent heat.
        self._wet = wp.array(
            np.array(
                [
                    self.bubbles is not None
                    and t.optical is None
                    and t.thermal.water_kg_m3 > 0
                    for t in patch.tags
                ],
                np.int32,
            ),
            dtype=int,
            device=device,
        )
        limit = 32768 if self.bubbles else 65536
        self._levels = min(17, limit // len(patch.tags))
        if self._levels < 2:
            raise ValueError("Too many distinct optical states")
        # Named layers can supply either of two distinct kinetic laws.
        laws = list(
            dict.fromkeys(
                t.thermal.kinetics for t in patch.tags if t.thermal.kinetics is not None
            )
        )
        if len(laws) > 2:
            raise ValueError("At most two concurrent damage laws")
        laws = (laws + [law for law in (SKIN, WALL) if law not in laws])[:2]
        kinds = [
            -1 if t.thermal.kinetics is None else 2 + laws.index(t.thermal.kinetics)
            for t in patch.tags
        ]
        self._kinds = wp.array(np.asarray(kinds, np.int32), dtype=int, device=device)
        flow = body and body.flow_per_s
        mesh = Mesh.from_patch(patch, self.factor, self.counts, flow)
        if body is not None:
            mesh = mesh.deepen(body.depth_mm, body.growth)
        self.heat = Heat(
            mesh,
            initial_c=initial_c,
            device=device,
            laws=tuple(laws),
            step_s=step_s,
            boiling_c=boiling_c,
        )
        self.coolant = film and Coolant(self.heat, film, self.air)
        if resolution is not None and resolution.cooldown_s < math.inf:
            self._coarse_at = resolution.cooldown_s
            k = _factor(mesh.shape, mesh.pitch_mm, 0.10)
            groups = _counts(mesh.dz_mm, [(0.060, 0.020), (math.inf, 0.05)])
            self._coarse = Cooldown(self.heat, k, groups)
        self.nest = None
        self._hold = 0.0
        self._dirty = False
        if resolution is not None:
            self.nest = Nest.make(
                self.heat,
                patch,
                self.factor,
                self.counts,
                resolution.vessel_margin_mm,
                resolution.sparse,
            )
            if self.nest:
                self._hold = min(resolution.vessel_hold_s, self._coarse_at)
                self.grid.nest = self.nest.window
        if patch.segments:
            self.heat.wall = Wall(self)
            if self._coarse:
                self._coarse.heat.wall = self.heat.wall
        self._scores = None
        self._parts = Components()

    def reset(self):
        """New independent exposure on this geometry, with unchanged inputs."""
        if self.coolant:
            self.coolant.reset()
        self.heat.recorder = None
        self.heat.reset()
        if self.heat.wall is not None:
            self.heat.wall.reset()
        if self.nest:
            self.nest.fine.reset()
        if self._coarse:
            self._coarse.heat.recorder = None
            self._coarse.heat.reset()
        self.grid.labels = self._native
        self.shots = 0
        self._pools = []
        self._age = 0.0
        self._emitted_at = -math.inf
        self._dirty = False
        self._last_time = None
        self._parts = Components()

    def _resolve(self):
        if self.nest and self._dirty:
            self.nest.update()
            self._dirty = False

    @property
    def _pending(self):
        """Does the parent grid know what the finer cells do not? 2: cell by cell."""
        return 2 if self.nest and self.nest.sparse else int(self._dirty)

    def _region(self):
        # Read without folding increments into the fine history. Observation
        # frequency must not change the order of floating-point additions.
        if self.nest:
            return (
                *(wp.vec3i(*v) for v in self.nest.window),
                self.nest.fine.t,
                self.nest.fine.history,
            )
        return wp.vec3i(), wp.vec3i(), self.heat.t, self.heat.history

    @property
    def bubbles(self):
        return self._bubbles

    @property
    def time_s(self):
        return self.heat.elapsed_s

    def _optics(self, nm, *, paired=False):
        grid = self.grid
        levels = self._levels if self.shots or paired else 1
        if self._last_palette != (nm, levels):
            scatter = self.bubbles.at(nm) if levels > 1 and self.bubbles else None
            grid.palette(_palette(self.patch.tags, nm, levels), levels, voids=scatter)
            self._last_palette = nm, levels
        if self.shots and self._last_time != self.time_s:
            if self._updated is None:
                self._updated = wp.empty_like(self._native)
            _, ny, nx = grid.shape
            wp.launch(
                _state,
                dim=self._native.size,
                inputs=[
                    nx,
                    ny,
                    self.factor,
                    levels,
                    len(self.patch.tags),
                    grid.parent_z,
                    self._kinds,
                    self._native,
                    self.heat.history,
                    *self._region()[:2],
                    (self.nest.fine if self.nest else self.heat).history,
                    self._pending,
                    self.heat.phase,
                    (self.nest.fine if self.nest else self.heat).phase,
                    self._parts,
                    self._wet,
                    self._updated,
                ],
                device=self.device,
                record_tape=False,
            )
            if self.heat.wall is not None:
                self.heat.wall.colour(levels, len(self.patch.tags), self._updated)
            grid.labels = self._updated
            self._last_time = self.time_s
        return grid

    def balance(self):
        return (self._coarse or self.heat).balance()

    def cut(self, line):
        """Read the current x,y line in mm. No change to clock or recorders."""
        return Section.snapshot(self, line)

    def refill(self, pieces, blood_c=33.0):
        """Replace only the selected lumen segments with fresh liquid blood.

        The mask follows Patch.segments. This instantaneous exchange leaves
        tissue, wall probes and the clock alone. balance()['refill_j'] is the
        cumulative net enthalpy removed, negative for a warmer inflow.
        """
        exchange(self, pieces, blood_c)

    def _remaining(self, fresh=None):
        """Keep older films only outside the growing new spray footprint.

        The fractional part of a rim pixel is covered first. This is exact
        for nested disks and approximates subpixel intersections of two rims.
        Newest first keeps total coverage bounded by one.
        """
        now = self.time_s
        for until, f, bath in self._pools:
            if until > now + 1e-12:
                if fresh is None:
                    yield until, f, bath
                else:
                    left = np.maximum(f - fresh, 0.0)
                    fresh = np.maximum(fresh - f, 0.0)
                    if left.any():
                        yield until, left, bath

    def _intervals(self, seconds, *, active=None):
        """Split exactly at each expiry; time advances in the caller."""
        while self.coolant and self.coolant.active and seconds > 1e-13:
            span = min(seconds, LOOK_S)
            yield span, dict(bath=self.air, pools=(), film=self.coolant)
            seconds -= span
            self.coolant.settle()
        most = math.inf if self.heat.flow is None else 1.0
        while seconds > 1e-13:
            f, bath = active if active is not None else (None, self.air)
            films = list(self._remaining(f))
            span = min([seconds, most] + [t - self.time_s for t, _, _ in films])
            yield (
                span,
                dict(
                    bath=bath,
                    coverage=f,
                    channel=1 if active else 0,
                    pools=tuple((g, p, 2) for _, g, p in films),
                ),
            )
            seconds -= span
        self._pools = list(self._remaining())

    def wait(self, seconds):
        if not 0 <= seconds < math.inf:
            raise ValueError("Expected nonnegative time")
        for span, boundary in self._intervals(seconds):
            self._cool(span, **boundary)

    def _cool(self, span, **boundary):
        self._parts.pending = 1
        active = min(span, max(self._coarse_at - self._age, 0.0))
        if "film" in boundary:  # which lies on the finer grid
            active = span
        detail = min(active, max(0.0, self._emitted_at + self._hold - self.time_s))
        if detail > 1e-13:
            self._resolve()
            self.heat.advance(detail, nest=self.nest, background=self.air, **boundary)
        # The mean of a cold wall and boiling blood would force
        # immediate condensation and put that energy in the wall.
        # Defer spatial averaging until all the water is liquid.
        if self.nest and self.heat.boiling_c is not None:
            hot_bath = (
                max(
                    self.air.bath_c,
                    boundary["bath"].bath_c,
                    *(p.bath_c for _, p, _ in boundary["pools"]),
                )
                >= self.heat.boiling_c
            )
            while span - detail > 1.0e-13 and (
                hot_bath
                or (
                    not self._dirty
                    and (self.nest.fine.saturated() or self.heat.saturated())
                )
            ):
                self._resolve()
                step = span - detail if hot_bath else min(span - detail, 0.01)
                self.heat.advance(step, nest=self.nest, background=self.air, **boundary)
                detail += step
            active = max(detail, active)
        if active - detail > 1e-13:
            self.heat.advance(active - detail, background=self.air, **boundary)
            self._dirty = True
        if span - active > 1e-13:
            self._coarse.advance(span - active, background=self.air, **boundary)
            self._dirty = True
        self._age += span

    def spray(self, spray, center_mm=(0.0, 0.0)):
        """Coolant without light. Without a `film` it stays for `spray.pool_ms`."""
        self._spray(replace(spray, center_mm=tuple(center_mm)), None)

    def _spray(self, spray, beam):
        self.wait(spray.start_ms * 0.001)
        ms = spray.duration_ms
        if ms and self.coolant:
            self.coolant.spread(self._supply(spray, beam))
            self.wait(0.001 * ms)
            self.coolant.stop()
        elif ms:
            steps = 1 if spray.diameter_mm else min(30, math.ceil(ms / 2.0))
            for j in range(steps):
                f = spray.coverage(self.heat.mesh, beam, (j + 0.5) * ms / steps)
                self._age = 0.0
                for span, boundary in self._intervals(
                    0.001 * ms / steps, active=(f, spray.spray)
                ):
                    self._cool(span, **boundary)
            self._age = 0.0
            f = spray.coverage(self.heat.mesh, beam)
            self._pools = list(self._remaining(f))
            if spray.pool_ms > 0 and f.any():
                self._pools.insert(
                    0, (self.time_s + 0.001 * spray.pool_ms, f, spray.pool)
                )
        self.wait(0.001 * spray.delay_ms)

    def _supply(self, spray, beam):
        """Relative to the middle, by surface cell. A given diameter is a fixed mask."""
        mesh = self.heat.mesh
        if spray.diameter_mm:
            return spray.coverage(mesh, beam)
        x, y = spray.center(beam)
        rows, columns = (
            (np.arange(n) + 0.5 - 0.5 * n) * mesh.pitch_mm for n in mesh.shape[1:]
        )
        return self.coolant.film.share(np.hypot(columns - x, rows[:, None] - y))

    def _radii(self, beam, nm):
        # Variance reduction in the very dim halo, tested at 595 nm.
        # It only changes sampling. No fitted intensity or dose correction.
        if not self.split or nm not in (585, 595) or beam.diameter_mm < 6:
            return ()
        far = np.linalg.norm(self.grid.width[:2] * 0.5 + np.abs(beam.center_mm))
        r = np.linalg.norm(beam.ellipse_mm[0])
        # Place nine rings from 0.30 to 5.50 mm beyond the major radius.
        # The longer optical medium otherwise over-samples deep return
        # paths in the corners at the expense of the inner halo.
        steps = 0.30 + 0.65 * np.arange(9)
        return tuple(r + x for x in steps if r + x < far)

    def fire(
        self,
        beam,
        pulse_ms,
        spray=None,
        *,
        wavelength_nm=None,
        rays=None,
        seed=None,
        section=None,
    ):
        if not 0 < pulse_ms < math.inf:
            raise ValueError("Expected pulse duration in ms")
        nm = self.wavelength_nm if wavelength_nm is None else wavelength_nm
        rays = self.rays if rays is None else rays
        seed = (self.seed + self.shots) % (1 << 31) if seed is None else seed
        # Validate the beam and coefficients before advancing the clock.
        entry(beam, self.patch.index)
        rays, _, seed = packet_counts(rays, 32, seed)
        if nm != self._last_palette[0]:
            _palette(self.patch.tags, nm, 1)
        movie = Section(self, section, pulse_ms) if section is not None else None
        if self.shots and self.bubbles:
            self.bubbles.at(nm)  # validate before changing the clock
        if spray is not None:
            self._spray(spray, beam)
        self._resolve()
        start = self.time_s
        light = self._optics(nm).shoot(
            beam, rays=rays, seed=seed, branches=self._radii(beam, nm), sides=self.sides
        )
        if movie is not None:
            (self.heat.recorder or Recorder(self)).begin(self, movie)
        self._illuminate(light, 0.001 * pulse_ms)
        return Pulse(start, self.time_s, nm, light, movie)

    def _illuminate(self, light, seconds):
        """Deposit a single frozen light field across boundary changes."""
        self._parts.pending = 1
        for d, boundary in self._intervals(seconds):
            self.heat.advance(
                d,
                light=light,
                parts=math.ceil(10 * d / seconds),
                fraction=d / seconds,
                nest=self.nest,
                background=self.air,
                **boundary,
            )
        self.shots += 1
        self._age = 0.0
        self._emitted_at = self.time_s

    def surface_c(self, depth_um=None):
        """Ideal thermal observation in °C. Pixels span 0.1 mm in [y, x].

        By default extrapolate to the face through the half-cell resistance.
        A positive depth_um selects an exponentially weighted IR channel
        instead. Neither observation adds camera noise or thermal lag.
        """
        from .readout import infrared

        return infrared(self, depth_um)

    def damage(self):
        from .readout import Readout

        if self._scores is None:
            self._scores = Readout(self)
        return self._scores.read(self)

    def picture(
        self, wavelengths_nm=(460, 550, 630), *, rays=None, seed=None, paired=True
    ):
        from .reflectance import picture

        if seed is None:
            seed = next(_CAMERA) % (1 << 31)
        return picture(
            self,
            wavelengths_nm,
            self.rays if rays is None else rays,
            seed,
            paired=paired,
        )
