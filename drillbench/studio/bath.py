"""One-way coupling from accepted cut history to the saline and packet state."""

from dataclasses import dataclass, asdict, replace
from time import perf_counter

import numpy as np

from .cloud import release, account, DEPOSITED, SUSPENDED, MINERAL
from .current import Boundary, Chamber, Fluid, FREE, STOCK, BURR
from .cut import Layer
from .lamina import TOP, RADIUS
from .particles import Particles, DENSE
from .capacity import Inlet, Packing, subdivide, PACKING
from .outlet import discharge, outlets
from .saline import IRRIGATION, NU, transmission, pump_ml_min
from .wet import ENGINE, PROJECTED, SUSPENSION, REFLECTED, MIXED
from .mixture import Mixture, JAM
from .momentum import Momentum
from .reflection import Reflected


@dataclass(frozen=True, slots=True)
class Resolution:
    pitch: float = 1 / 3
    step_s: float = 0.001
    flow_s: float = 0.01
    fill: float = PACKING
    inertia: bool = True
    convection: bool | None = None
    coupling_s: float | None = None
    offset_s: float | None = 0.0
    hindered_n: float = 0.0
    reflected: bool = False
    outlet_mm: float = 0.0
    feedback: bool = False
    max_extinction_mm2: float = 0.0

    @property
    def engine(self):
        if self.feedback:
            return MIXED
        if self.reflected:
            return REFLECTED
        if self.hindered_n:
            return SUSPENSION
        return ENGINE if self.inertia else PROJECTED

    def __post_init__(self):
        if self.convection is None:
            object.__setattr__(self, "convection", self.inertia)
        if self.coupling_s is None:
            object.__setattr__(self, "coupling_s", self.step_s)
        if not (
            type(self.inertia) is bool
            and type(self.convection) is bool
            and (self.inertia or not self.convection)
            and type(self.hindered_n) in (float, int)
            and 0.0 <= self.hindered_n <= 6.0
            and type(self.reflected) is bool
            and type(self.feedback) is bool
            and type(self.max_extinction_mm2) in (float, int)
            and (
                self.max_extinction_mm2 == 0.0
                or 1.0e-5 <= self.max_extinction_mm2 <= 1.0
            )
            and (
                not self.feedback
                or (self.reflected and self.hindered_n > 0.0 and self.fill < JAM)
            )
            and type(self.outlet_mm) in (float, int)
            and 0.0 <= self.outlet_mm <= 1.3
            and (self.reflected or not self.outlet_mm)
            and (self.convection or not (self.hindered_n or self.reflected))
            and 0.0001 <= self.step_s <= self.flow_s <= 0.02
            and 0.1 <= self.pitch <= 2 / 3
            and 0.50 <= self.fill <= 0.64
            and self.step_s <= self.coupling_s <= self.flow_s
            and (
                not self.inertia
                or (
                    self.coupling_s <= 0.002
                    and NU * self.coupling_s / self.pitch**2 <= 0.12
                )
            )
            and (self.offset_s is None or 0.0 <= self.offset_s < self.flow_s)
            and all(
                abs(t * 1.0e6 - round(t * 1.0e6)) < 1.0e-7
                for t in (self.flow_s, self.coupling_s, self.offset_s or 0.0)
            )
        ):
            raise ValueError("Invalid resolution")


@dataclass(slots=True)
class State:
    time_s: float
    tick: int
    boundary: Boundary
    position_mm: np.ndarray
    status: np.ndarray
    changed_us: np.ndarray

    def balance(self, source):
        n = len(self.status)
        return account(source.phase[:n], self.status, source.volume_mm3[:n])


def reference(tape, source, irrigation=IRRIGATION):
    """Homogeneous comparator for the actual /2 mineral size distribution."""
    r = tape.trial
    s = r.samples
    # Keep the mixing comparator on the same cut window for both post-stop arms.
    duration = s["time_s"][(tape.wash_tick or len(s)) - 1]
    dominant = s["layer_mm3"].argmax(axis=1) == Layer.CORTEX
    t = s["dt_s"][dominant].sum()
    i = source.phase == MINERAL
    j = dominant[np.searchsorted(s["time_s"], source.time_s)]
    v, d = source.volume_mm3[i], source.diameter_mm[i]
    throughput = irrigation * 1000 / 60 * duration
    return dict(
        mineral_mm3_s=float(v.sum() / duration),
        cortex_dominant_mm3_s=float(source.volume_mm3[i & j].sum() / t) if t else None,
        fraction=float(v.sum() / throughput) if throughput else None,
        diameter_mm=float(v.sum() / (v / d).sum()) if len(v) else None,
        transmission_10mm=transmission(10.0, throughput, v, d) if throughput else None,
    )


class Bath:
    """Step, inspect, then choose the mouth for the next interval.

    Geometry is sampled on the left. A dedicated knot at each complete column
    release prevents a basal shortcut before the mechanical breakthrough.
    """

    def __init__(
        self,
        tape,
        *,
        resolution=Resolution(),
        source=None,
        irrigation=IRRIGATION,
        device=None,
    ):
        self.tape = tape
        self.resolution = resolution
        self.irrigation = irrigation
        self.source = self._discharge(source)
        box = Chamber(resolution.pitch)
        if resolution.feedback:
            self.fluid = Mixture(box, device=device)
        elif resolution.reflected:
            self.fluid = Reflected(box, device=device)
        elif resolution.inertia:
            self.fluid = Momentum(box, device=device, convection=resolution.convection)
        else:
            self.fluid = Fluid(box, device=device)
        self.cloud = Particles(
            self.fluid, self.source, parent_h=tape.trial.world.grid.h
        )
        self.inlet = Inlet(self.fluid)
        self.cloud.kind = self.inlet.space
        self.packing = Packing(
            self.cloud, resolution.fill, exponent=resolution.hindered_n
        )
        if resolution.feedback:
            self.fluid.bind(self.packing.concentration)
        self.mapping = self.fluid.box.index_map(tape.trial.world.grid)
        self._timeline()
        self.elapsed_us = 0
        self.flux_ml = np.zeros(3, float)
        self.max_relative = 0.0
        self.max_div = 0.0
        self.peak_iterations = 0
        self.restarts = 0
        self.over = 0
        self.solves = 0
        self.last = None
        self.stamp = None
        self.wall = 0.0

    def _discharge(self, source):
        """Every packet the finished cut will release, in order of release."""
        tape, resolution = self.tape, self.resolution
        raw = release(tape.trial) if source is None else source
        self.raw_count = len(raw.time_s)
        positions = outlets(tape, raw)
        displacement = np.linalg.norm(positions.position_mm - raw.position_mm, axis=1)
        self.travel = (
            np.percentile(displacement, [50, 95, 100]).tolist()
            if self.raw_count
            else []
        )
        sites = subdivide(
            positions,
            resolution.pitch,
            max_extinction_mm2=resolution.max_extinction_mm2,
        )
        result = discharge(tape, sites, resolution.outlet_mm)
        if resolution.outlet_mm and self.raw_count:
            origin = subdivide(
                raw, resolution.pitch, max_extinction_mm2=resolution.max_extinction_mm2
            ).position_mm
            shift = np.linalg.norm(result.position_mm - origin, axis=1)
            self.travel = np.percentile(shift, [50, 95, 100]).tolist()
        return result

    def _timeline(self):
        """Clock and boundary changes of the finished cut."""
        s = self.tape.trial.samples
        self._clock()
        self.total = int(self.times[-1])
        self.events = np.unique(np.r_[self.events, self.total])
        self.tip0 = s["target_mm"][0].copy() - TOP
        self.tip0[2] = RADIUS
        self.baseline = reference(self.tape, self.source, self.irrigation)

    def _clock(self):
        """Accepted samples, and the instants at which a boundary opens or turns."""
        s = self.tape.trial.samples
        self.seconds = np.r_[0.0, s["time_s"]]
        self.times = np.rint(self.seconds * 1.0e6).astype(np.int64)
        gate = self.tape.unsealed
        gate = gate[(gate > 0) & (gate < len(self.times))]
        changes = np.flatnonzero(np.diff(s["rpm"])) + 1
        self.events = np.unique(np.r_[self.times[gate], self.times[changes]])

    @property
    def time_s(self):
        return self.elapsed_us / 1.0e6

    def tick(self):
        return int(np.searchsorted(self.times, self.elapsed_us, side="right") - 1)

    def rotor(self):
        i = self.tick()
        samples = self.tape.trial.samples
        if not i:
            return tuple(self.tip0), float(samples["rpm"][0])
        s = samples[i - 1]
        return tuple(s["tip_mm"] - TOP), float(s["next_rpm"])

    def _geometry(self, mouth, suction):
        tip, rpm = self.rotor()
        condition = Boundary(tip, rpm, mouth, suction, self.irrigation)
        i = self.tick()
        stamp = (
            self.tape.ends[i - 1] if i else 0,
            np.searchsorted(self.events, self.elapsed_us, side="right"),
        )
        if self.stamp == stamp and self.last == condition:
            return None, False
        shape = None
        if self.stamp != stamp:
            shape = self.tape.solid(i, fluid=True)[self.mapping]
        self.stamp = stamp
        self.last = condition
        return shape, True

    def _carrier(self, shape, changed, dt):
        f = self.fluid
        if self.resolution.inertia:
            f.update(shape, self.last, dt=dt)
        elif changed:
            f.update(shape, self.last)
        else:
            return
        if changed:
            self.inlet.refresh()
        self.solves += 1
        self.max_div = max(self.max_div, f.peak)
        self.peak_iterations = max(self.peak_iterations, f.iterations)
        self.restarts += int(f.restarted)
        self.over += int(f.peak > 1.0)
        a, b, c = f.flux
        self.max_relative = max(self.max_relative, abs(a - b - c) / max(1.0e-15, a))

    def advance(self, until, *, mouth=None, suction=0.0, motion=None):
        end = round(until * 1.0e6)
        if end <= self.elapsed_us or end > self.total + 60_000_000:
            raise ValueError("Invalid time horizon")
        start = perf_counter()
        step = round(self.resolution.flow_s * 1.0e6)
        offset = self.resolution.offset_s
        interval = round(self.resolution.coupling_s * 1.0e6)
        if motion is not None:
            motion.command(mouth, self.elapsed_us)
        while self.elapsed_us < end:
            now = self.elapsed_us
            span = (
                step if offset is None else step - (now - round(offset * 1.0e6)) % step
            )
            stop = min(end, now + span)
            j = np.searchsorted(self.events, now, side="right")
            if j < len(self.events):
                stop = min(stop, int(self.events[j]))
            if motion is not None:
                # A moving mouth is a boundary update at every liquid
                # interval, even between slower stock samples. During a
                # hold, test all mechanical segments without resampling
                # the static controls on a different clock.
                if motion.moving:
                    stop = min(stop, now + interval)
                motion.step(now, stop)
                if motion.failed:
                    # Advance through the part of this interval before impact.
                    # The command path keeps the exact (sub-microsecond) event.
                    stop = min(stop, int(motion.tool.failure_s * 1.0e6))
                    if stop <= now:
                        break
                mouth = motion.mouth
            shape, changed = self._geometry(mouth, suction)
            if motion is not None:
                if shape is not None:
                    motion.stock = shape
                if suction:
                    span_s = (stop - now) * 1.0e-6
                    if motion.open_bore(self.last.tip):
                        motion.active_s += span_s
                    else:
                        self.last = replace(self.last, suction=0.0)
                        motion.occluded_s += span_s
            moving = False
            if self.tape.wash_tick is not None and self.tick() >= self.tape.wash_tick:
                # Keep the accepted servo motion across all liquid substeps.
                # Ignore numerical drift below 0.1 micrometre per second.
                v = self.tape.trial.samples["velocity_mm_s"][self.tick() - 1]
                moving = float(v @ v) > 1.0e-8
            while self.elapsed_us < stop:
                t = self.elapsed_us
                until_us = min(t + interval, stop)
                self._carrier(shape, changed, (until_us - t) * 1.0e-6)
                shape, changed = None, False
                self.cloud.advance(
                    t * 1.0e-6, until_us * 1.0e-6, self.resolution.step_s, moving=moving
                )
                self.packing.enforce(self.cloud.kind)
                self.flux_ml += self.fluid.flux * ((until_us - t) / 60.0e6)
                self.elapsed_us = until_us
            if motion is not None and motion.failed:
                break
        self.wall += perf_counter() - start

    def state(self):
        p = self.cloud
        n = p.end
        return State(
            self.time_s,
            self.tick(),
            self.last,
            p.position.numpy()[:n].copy(),
            p.status.numpy()[:n].copy(),
            p.changed.numpy()[:n].copy(),
        )

    def report(self):
        state = self.state()
        p = self.cloud
        source = self.source
        a, b = state.balance(source)
        n = len(state.status)
        x = state.position_mm
        u = self.fluid.box
        cells = np.floor((x - u.lower) / u.pitch).astype(int) + 1
        if not np.isfinite(x).all() or (cells < 0).any() or (cells >= u.shape).any():
            raise RuntimeError("Packet outside the chamber")
        kind = self.fluid.kind.numpy()
        code = kind[tuple(cells.T)]
        if np.any((state.status == SUSPENDED) & (code != FREE)):
            raise RuntimeError("Suspended material crossed a solid boundary")
        # Classify a multi-layer bed by its actual support. A stationary
        # tool and the chamber floor cannot count as residual bone coating.
        base = cells.copy()
        base[:, 2] -= 1
        support = kind[tuple(base.T)]
        layers = p.bed.numpy().reshape(u.shape)
        while True:
            deeper = (
                (state.status == DEPOSITED)
                & (support == FREE)
                & (layers[tuple(base.T)] > DENSE)
            )
            if not deeper.any():
                break
            base[deeper, 2] -= 1
            support[deeper] = kind[tuple(base[deeper].T)]
        stock = (support == STOCK) & (code == FREE)
        mineral = source.phase[:n] == MINERAL
        bed = state.status == DEPOSITED
        volumes = source.volume_mm3[:n]
        errors, lifts = map(int, p.counter.numpy())
        inlet, portal, suction = map(float, self.flux_ml)
        relative = abs(inlet - portal - suction) / max(inlet, 1.0e-15)
        last = self.fluid.check()
        if (
            errors
            or max(relative, self.max_relative, a.relative, b.relative) > 1.0e-6
            or last.wall_leak
        ):
            raise RuntimeError("Unresolved packet travel or mass imbalance")
        if self.time_s >= self.total / 1.0e6:
            r = self.tape.trial.summary
            if not np.allclose(
                [a.released, b.released],
                [r["mineral_mm3"], r["marrow_mm3"] + r["pore_mm3"]],
                rtol=1.0e-9,
                atol=1.0e-9,
            ):
                raise RuntimeError("Missing /2 release")
        shift = p.shift.numpy()[:n]
        settings = asdict(self.resolution)
        if not self.tape.access and not self.resolution.max_extinction_mm2:
            settings.pop("max_extinction_mm2")
        return dict(
            engine=self.resolution.engine,
            task=self.tape.task,
            time_s=self.time_s,
            inputs=self.tape.trial.summary["emissions"],
            resolution=settings,
            mineral_mm3=asdict(a),
            marrow_mm3=asdict(b),
            max_material_relative=max(a.relative, b.relative),
            water_ml=dict(
                inlet=inlet, portal=portal, aspirated=suction, relative=relative
            ),
            max_flow_relative=float(self.max_relative),
            cold_retries=self.restarts,
            peak_divergence_s=self.max_div,
            solves=self.solves,
            over_1_per_s=self.over,
            max_iterations=self.peak_iterations,
            mineral_on_stock_mm3=float(volumes[bed & mineral & stock].sum()),
            mineral_on_floor_mm3=float(
                volumes[bed & mineral & stock & (x[:, 2] < 0)].sum()
            ),
            mineral_on_tool_mm3=float(volumes[bed & mineral & (support == BURR)].sum()),
            trapped_mm3=float(volumes[bed & (code != FREE)].sum()),
            raw_packets=self.raw_count,
            packing=self.packing.report(),
            release_offset_mm=self.travel,
            raster_adjustment_mm=np.percentile(shift, [50, 95, 100]).tolist()
            if n
            else [],
            resuspensions=lifts,
            packets=n,
            well_mixed=self.baseline,
            unconfined_disk_ml_min=pump_ml_min(self.tape.trial.world.case.rpm, RADIUS),
        )
