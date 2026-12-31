"""Pressure, cut, tube and two material ledgers on one physical clock."""

from dataclasses import dataclass, asdict
from functools import partial
import math

import numpy as np

from ..engine import wp
from .bath import Bath
from .blood import Blood
from .cannula import Path, PORTAL, Roof
from .current import Boundary, FREE
from .hydraulics import Circuit, Supply
from .lamina import RADIUS, TOP
from .lavage import DEFAULT_ACCESS
from .pressure_flow import PressureFlow, carrier_interval
from .sheath import JetFlow
from .wound import Wound, Lesion

TASK = "l4-bleed/1"
PRESSURE = 37.0  # fixture alarm, not a lumbar injury threshold
HEIGHT_RATE = 5.0
SHUTDOWN = "air_ingress"


@dataclass(frozen=True, slots=True)
class Control:
    valve: bool = False
    vacuum_mmhg: float = 0.0
    mouth_mm: tuple = PORTAL
    height_cm: float = 50.0
    drill_stop: bool = False
    hemostasis: bool = False

    def __post_init__(self):
        p = self.mouth_mm
        if (
            any(
                type(v) is not bool
                for v in (self.valve, self.drill_stop, self.hemostasis)
            )
            or type(self.vacuum_mmhg) not in (int, float)
            or not -120.0 <= self.vacuum_mmhg <= 0.0
            or type(self.height_cm) not in (int, float)
            or not 0.0 <= self.height_cm <= 100.0
            or not isinstance(p, tuple)
            or len(p) != 3
            or any(type(v) not in (int, float) or not -7.0 <= v <= 7.0 for v in p)
        ):
            raise ValueError("Invalid bleed task action")

    def feed(self, actual_height):
        return Supply(actual_height, self.vacuum_mmhg if self.valve else None)


def move_height(before, goal, seconds):
    limit = HEIGHT_RATE * seconds
    return before + max(-limit, min(limit, goal - before))


def above(p, q, dt):
    """Time strictly above the scenario marker under linear interpolation."""
    if max(p, q) <= PRESSURE:
        return 0.0
    if min(p, q) >= PRESSURE:
        return dt
    return dt * (max(p, q) - PRESSURE) / abs(q - p)


@wp.kernel
def _gate(
    port: wp.array3d(dtype=wp.vec3i),
    section: wp.array3d(dtype=int),
    portal: bool,
    mouth: bool,
):
    i, j, k = wp.tid()
    code = port[i, j, k]
    # The legacy particle integrator treats a labelled mouth as an exit.
    # Keep the hydraulic opening but disable capture when no fluid leaves.
    if code[0] == 2:
        section[i, j, k] = wp.where(portal, 2, 0)
    elif code[2] == 3 or section[i, j, k] == 3:
        section[i, j, k] = wp.where(mouth and code[2] == 3, 3, 0)


def gate_particles(f, r):
    f._launch(_gate, f.ports, f.section, r.outlet > 0.0, r.suction > 0.0)


class ChamberRun(Bath):
    """Run a pressure episode on an immutable /2 emission and stock history.

    Pauses hold the accepted arm sample and spindle. Liquid, blood, tube and
    already emitted material continue in physical time. Restarting resumes
    the mechanical history. This models an ideal brake without a new RPM ramp.
    """

    def __init__(
        self,
        tape,
        *,
        lesion=Lesion(),
        circuit=Circuit(),
        resolution=DEFAULT_ACCESS,
        jet=None,
        device=None,
    ):
        if not (tape.access and tape.withdraw and resolution.feedback):
            raise ValueError("Expected the full wet withdrawal and mixture")
        super().__init__(tape, resolution=resolution, device=device)
        f = self._water(jet)(
            self.fluid.box, device=self.fluid.device, circuit=circuit
        )
        if resolution.coupling_s > carrier_interval(f.box) + 1e-12:
            raise ValueError("High-resolution pressure transport needs shorter steps")
        # All inherited buffers are freshly allocated on this same grid.
        # Rebind before any kernel captures the velocity or geometry arrays.
        self.fluid = f
        self.inlet.water = f
        self.cloud.water = f
        self.fluid.bind(self.packing.concentration)
        self.wound = self._source(f, tape, lesion)
        self.blood = self._blood(f)
        self.motion = Path(self)
        self.motion.command(PORTAL, 0)
        self.height_cm = 50.0
        self.cut_us = 0
        self.paused = False
        self.failure = None
        self.terminal_s = None
        self.hemostasis_s = None
        self.gated = None
        self.last_flow = circuit.steady(Supply())
        self.flux_ml = np.zeros(6, float)
        self.max_seal_mn = 0.0
        self.high_s = 0.0
        self.peak_mmhg = self.low_mmhg = f.pressure
        self.first_wall_s = self.first_vein_s = None
        self.occluded_s = self.suction_s = 0.0
        self.cutting_s = self.blind_s = 0.0
        self.through_s = self.off_s = self.cleared_s = None
        self.times = np.asarray(self.times, dtype=np.int64)
        self._milestones()
        self._refresh()

    def _water(self, jet):
        """The kind of liquid, by where it enters."""
        return partial(JetFlow, jet=jet) if jet else PressureFlow

    def _blood(self, water):
        """What carries the blood in it."""
        return Blood(water)

    def _source(self, water, tape, lesion):
        """What bleeds into it."""
        return Wound.from_tape(water, tape, lesion, inlet=self.inlet)

    def _milestones(self):
        """Ticks of the finished cut at which the stages end."""
        tape = self.tape
        s = tape.trial.samples
        self.off_tick = int(
            np.flatnonzero((s["next_rpm"] == 0.0) & (s["phase"] == "stop"))[0] + 1
        )
        self.through_tick = (
            int(np.searchsorted(self.seconds, tape.trial.summary["through_s"]))
            if tape.trial.summary["through_s"] is not None
            else None
        )
        k = tape.wash_tick - 1
        inside = np.flatnonzero(s["tip_mm"][k:, 2] - TOP[2] < RADIUS)
        self.clear_tick = k + (int(inside[-1]) + 1 if inside.size else 0) + 1
        self._progress()

    def _progress(self):
        s = self.tape.trial.samples
        removed = s["layer_mm3"].sum(axis=1)
        self.progress = np.r_[0.0, np.cumsum(removed)]
        self.cutting = np.r_[
            0.0, np.cumsum(s["dt_s"] * ((removed > 0.0) & (s["rpm"] > 0.0)))
        ]

    def _moving(self):
        """An unpowered tool travels between two samples of its pose."""
        if self.tick() < self.tape.wash_tick:
            return False
        v = self.tape.trial.samples["velocity_mm_s"][self.tick() - 1]
        return float(v @ v) > 1.0e-8

    @property
    def time_s(self):
        return (
            self.terminal_s if self.terminal_s is not None else self.elapsed_us / 1.0e6
        )

    def tick(self):
        return int(np.searchsorted(self.times, self.cut_us, side="right") - 1)

    def rotor(self):
        p, rpm = super().rotor()
        return p, 0.0 if self.paused else rpm

    def _stock(self, tick):
        """Solid cells of the specimen on the liquid grid."""
        return self.tape.solid(tick, fluid=True)[self.mapping]

    def _refresh(self):
        pos = Boundary(*self.rotor(), self.motion.mouth, irrigation=0.0)
        i = self.tick()
        tag = (
            int(self.tape.ends[i - 1]) if i else 0,
            int(np.searchsorted(self.events, self.cut_us, side="right")),
        )
        if self.stamp == tag and self.last == pos:
            return
        stock = None
        if self.stamp != tag:
            stock = self._stock(i)
        self.stamp = tag
        self.last = pos
        self.fluid.geometry(stock, pos, sources=self.wound)
        if self.first_wall_s is None and self.wound.area_mm2:
            self.first_wall_s = self.time_s
        if self.first_vein_s is None and self.wound.lumen:
            self.first_vein_s = self.time_s

    def _step_tube(self, stop):
        m = self.motion
        if not self.paused:
            m.step(self.cut_us, self.cut_us + stop - self.elapsed_us)
        else:
            roof = None
            if min(m.mouth[2], m.goal[2]) < 0.0:
                roof = Roof(
                    self.tape.trial.world.grid, self.tape.solid(self.tick(), fluid=True)
                )
            tip = self.rotor()[0]
            m.tool.move((stop - self.elapsed_us) * 1e-6, m.goal, tip, tip, roof)
        if m.failed:
            return min(stop, math.floor(m.tool.failure_s * 1.0e6))
        return stop

    def _delay(self, us):
        # Source is a private copy produced by Bath. Preserve timestamps of
        # issued packets and delay only the not-yet-issued suffix.
        t = self.source.time_s
        t[self.cloud.end :] += us * 1.0e-6
        self.cloud.release_us.assign(np.rint(t * 1.0e6).astype(np.int32))

    def _advance_clock(self, until, blind):
        if not self.paused:
            old = self.tick()
            lag = self.elapsed_us - self.cut_us
            self.cut_us = until - lag
            new = self.tick()
            cut = float(self.cutting[new] - self.cutting[old])
            self.cutting_s += cut
            if blind:
                self.blind_s += cut
            for tag, i in (
                ("through_s", self.through_tick),
                ("off_s", self.off_tick),
                ("cleared_s", self.clear_tick),
            ):
                if i is not None and old < i <= new:
                    setattr(self, tag, (lag + int(self.times[i])) * 1.0e-6)
        self.elapsed_us = until

    def _interval(self, end, command, blind, moving):
        start = self.elapsed_us
        dt = (end - start) * 1.0e-6
        f = self.fluid
        before = f.pressure
        next_height = move_height(self.height_cm, command.height_cm, dt)
        r = f.drive(command.feed(next_height), self.wound.model, dt=dt)
        self.last_flow = r
        self.height_cm = move_height(self.height_cm, next_height, r.dt_s)
        if r.air:
            self.failure = SHUTDOWN
            self.terminal_s = start * 1e-6 + r.dt_s
            end = start + round(r.dt_s * 1e6)
        if not r.dt_s:
            return
        self.blood.advance(r.dt_s)
        self.flux_ml += f.outward * (r.dt_s / 60.0)
        self.max_seal_mn = max(self.max_seal_mn, r.seal_mn)
        self.high_s += above(before, f.pressure, r.dt_s)
        self.peak_mmhg = max(self.peak_mmhg, f.pressure)
        self.low_mmhg = min(self.low_mmhg, f.pressure)
        self.max_relative = max(self.max_relative, f.flux_error)
        self.max_div = max(self.max_div, f.peak)
        self.peak_iterations = max(self.peak_iterations, f.iterations)
        if command.valve:
            if r.suction > 0.0:
                self.suction_s += r.dt_s
            elif r.open_fraction == 0:
                self.occluded_s += r.dt_s
        mask = (f.revision, r.outlet > 0.0, r.suction > 0.0)
        if self.gated != mask:
            gate_particles(f, r)
            self.gated = mask
        if end > start:
            self.cloud.advance(
                start * 1.0e-6, end * 1.0e-6, self.resolution.step_s, moving=moving
            )
            self.packing.enforce(self.cloud.kind)
            self._advance_clock(end, blind)

    def advance(self, until, command, *, blind=False):
        end = round(until * 1.0e6)
        if (
            self.failure
            or self.hemostasis_s is not None
            or not isinstance(command, Control)
            or not self.elapsed_us < end <= self.total
        ):
            raise ValueError("Invalid pressure interval")
        if command.hemostasis:
            self.hemostasis_s = self.time_s
            self.paused = True
            return
        self.paused = command.drill_stop and self.tick() < self.off_tick
        if self.paused:
            self._delay(end - self.elapsed_us)
        m = self.motion
        m.command(command.mouth_mm, self.elapsed_us)
        span = round(self.resolution.flow_s * 1e6)
        offset = round((self.resolution.offset_s or 0.0) * 1e6)
        step = round(self.resolution.coupling_s * 1e6)
        while self.elapsed_us < end and self.failure is None:
            now = self.elapsed_us
            stop = min(end, now + span - (now - offset) % span)
            if not self.paused:
                j = np.searchsorted(self.events, self.cut_us, side="right")
                if j < len(self.events):
                    stop = min(stop, now + int(self.events[j]) - self.cut_us)
            if m.moving:
                stop = min(stop, now + step)
            stop = self._step_tube(stop)
            if stop > now:
                self._refresh()
                moving = self._moving()
                while self.elapsed_us < stop and self.failure is None:
                    self._interval(
                        min(stop, self.elapsed_us + step), command, blind, moving
                    )
            if m.failed and self.failure is None:
                self.failure = "tool_collision"
                self.terminal_s = m.tool.failure_s

    def report(self):
        f = self.fluid
        state = self.state()
        mineral, marrow = state.balance(self.source)
        p = self.cloud
        errors, retries = map(int, p.counter.numpy())
        if errors or max(mineral.relative, marrow.relative) > 1.0e-6:
            raise RuntimeError("Packet imbalance in pressure run")
        if p.end:
            from .cloud import SUSPENDED, EXITED

            ijk = (
                np.floor((state.position_mm - f.box.lower) / f.box.pitch).astype(int)
                + 1
            )
            # The precise portal crossing lies on the upper x face and
            # may round to the first halo cell. Only this sink may be there.
            exited = state.status == EXITED
            upper = -f.box.lower[0]
            xp, yp, zp = state.position_mm[exited].T
            if (
                not np.isfinite(state.position_mm).all()
                or np.any(abs(xp - upper) > 1.0e-5)
                or np.any(
                    np.hypot(yp - 1.5, zp - 4.0)
                    > 2.1 + f.box.pitch / math.sqrt(2) + 1.0e-5
                )
                or np.any(
                    (ijk[~exited] < 1) | (ijk[~exited] >= np.array(f.box.shape) - 1)
                )
                or np.any((ijk < 0) | (ijk >= np.array(f.box.shape)))
            ):
                raise RuntimeError("Unresolved packet position")
            kind = f.kind.numpy()[tuple(ijk.T)]
            if np.any((kind != FREE) & (state.status == SUSPENDED)):
                raise RuntimeError("Suspended packet in solid")
        target = float(self.progress[self.tick()])
        s = self.tape.trial.samples
        comp = int(s["pore_end"][self.tick() - 1]) if self.tick() else 0
        pore = float(self.tape.trial.pore["volume_mm3"][:comp].sum(dtype=float))
        if not math.isclose(
            mineral.released + marrow.released,
            target + pore,
            abs_tol=1.0e-8,
            rel_tol=1.0e-8,
        ):
            raise RuntimeError("Cut and released volumes disagree")
        total = abs(float(self.flux_ml.sum())) / max(
            1.0e-12, float(np.max(abs(self.flux_ml)))
        )
        blood = self.blood.report()
        issued = -float(self.flux_ml[4] + self.flux_ml[5])
        dose = abs(blood.released_ml - issued) / max(issued, 1.0e-15)
        if max(total, self.max_relative, dose) > 1.0e-6 or (
            f.steps and f.check().wall_leak
        ):
            raise RuntimeError("Hydraulic ledger mismatch")
        tool = self.motion.tool
        return dict(
            engine=f.engine,
            task=TASK,
            inputs=self.tape.trial.summary["emissions"],
            time_s=self.time_s,
            cut_clock_s=self.cut_us * 1.0e-6,
            pause_s=(self.elapsed_us - self.cut_us) * 1.0e-6,
            cut_complete=self.off_s is not None,
            cutting_s=self.cutting_s,
            blind_cutting_s=self.blind_s,
            removed_mm3=target,
            planned_mm3=float(self.progress[-1]),
            through_s=self.through_s,
            off_s=self.off_s,
            cleared_s=self.cleared_s,
            hemostasis_s=self.hemostasis_s,
            failure=self.failure,
            contacts=tool.contacts,
            contact_s=tool.contact_s,
            mouth_mm=self.motion.mouth,
            tool_collision=self.motion.failed,
            occluded_s=self.occluded_s,
            suction_s=self.suction_s,
            max_seal_mn=self.max_seal_mn,
            max_pressure_mmhg=self.peak_mmhg,
            min_pressure_mmhg=self.low_mmhg,
            pressure_above_37_s=self.high_s,
            first_wall_s=self.first_wall_s,
            first_vein_s=self.first_vein_s,
            blood_ml=issued,
            blood=dict(**asdict(blood), relative=blood.relative, dose_error=dose),
            water_ml=dict(
                zip(
                    ("inlet", "portal", "aspirated", "storage", "wall", "vein"),
                    map(float, self.flux_ml * [-1, 1, 1, 1, -1, -1]),
                )
            ),
            relative_flow=total,
            max_flow_relative=self.max_relative,
            solves=f.steps,
            skipped=f.skipped,
            skip_fraction=f.skip_fraction,
            peak_divergence_s=self.max_div,
            max_iterations=self.peak_iterations,
            mineral_mm3=asdict(mineral),
            marrow_mm3=asdict(marrow),
            max_material_relative=max(mineral.relative, marrow.relative),
            cold_retries=retries,
            packets=p.end,
            packing=self.packing.report(),
            device=str(f.device),
            resolution=asdict(self.resolution),
        )
