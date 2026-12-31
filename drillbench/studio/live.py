"""Cut and liquid on one clock, both driven by commands given while they run.

The recorded tasks compute the whole cut first and then wash it. Here the arm
advances by one policy interval, its new samples, freed cells and packets are
appended, and the liquid follows over the same interval. The liquid does not
load the arm, so this order loses nothing. The same commands give the same
state as a recording, packet by packet.
"""

from dataclasses import dataclass, fields
import math

import numpy as np

from ..engine import wp
from . import bleed
from .blood_optics import PathLength, observe
from .capacity import CAP, subdivide
from .cloud import Source, release
from .cut import MARROW, PARCEL, PHASE_INTERFACE
from .lamina import Experiment, RADIUS, TOP
from .outlet import discharge, outlets
from .perfusion import ChamberRun
from .sweep import DT, Action, Recorder, SAMPLES, Sweep, Trial
from .visibility import FACTOR, SEED, Aperture
from .wet import Openings, Tape

PACKETS = 4_000_000  # room for twice the bone of the widest reference opening
LATER = np.iinfo(np.int32).max  # a tick or cell event that has not happened
UNRELEASED_S = 2000.0  # beyond every horizon, and still a 32-bit microsecond


@dataclass(frozen=True, slots=True)
class Motion:
    """Where the burr centre goes until the next command. Specimen frame, mm."""

    target_mm: tuple | None = None
    speed_mm_s: float = 0.0
    rpm: float = 0.0

    def __post_init__(self):
        Action((0.0, 0.0, self.speed_mm_s), self.rpm)
        p = self.target_mm
        if self.speed_mm_s < 0.0 or (
            p is not None and (len(p) != 3 or not np.isfinite(p).all())
        ):
            raise ValueError("Invalid arm command")

    def __call__(self, world):
        while True:
            v = np.zeros(3)
            if self.target_mm is not None and self.speed_mm_s:
                left = np.asarray(self.target_mm) + TOP - world.drive.target
                distance = math.hypot(*left)
                if distance > 1.0e-9:
                    v = left / max(world.dt, distance / self.speed_mm_s)
            yield Action(tuple(v), self.rpm), "live", 0


class Machine:
    """The cutting engine and its growing record."""

    def __init__(
        self,
        case=Experiment(),
        *,
        h=1 / 3,
        dt=DT,
        capture=False,
        start_mm=None,
        rpm=None,
    ):
        start = None if start_mm is None else TOP + np.array(start_mm, float)
        self.world = w = Sweep(case, h=h, dt=dt, start=start)
        if rpm is not None:
            w.drive.set_rpm = w.drive.rpm = float(rpm)
        self.log = Recorder(w, capture)
        self.openings = Openings(w)
        self.start = w.drive.target.copy()
        self.spindle = float(w.drive.rpm)
        self.sent = [0, 0, 0]
        empty = [np.empty(0, x) for x in (SAMPLES, PARCEL, MARROW, MARROW)]
        self.tape = Tape(
            Trial(w, *empty, self.log.frames, dict(emissions=PHASE_INTERFACE)),
            np.empty(0, np.int32),
            np.empty(0, np.int32),
            self.openings.unsealed,
            LATER,
            True,
            True,
        )

    @property
    def elapsed_us(self):
        return round(self.world.grid.elapsed * 1.0e6)

    def run(self, until_us, commands):
        """Accept ticks until this time. Return the new part of the record."""
        w = self.world
        while self.elapsed_us < until_us:
            command = next(commands, None)
            if command is None:
                raise ValueError("The arm ran out of commands")
            action, phase, turn = command
            for row in w.intervals(action):
                self.openings.add(w, row)
                self.log.add(row, phase, turn)
        return self._append()

    def _append(self):
        tape, log = self.tape, self.log
        trial = tape.trial
        old = trial.samples
        rows = np.array(log.records[len(old) :], dtype=SAMPLES)
        trial.samples = np.concatenate((old, rows))
        tape.ends = np.array(self.openings.ends, np.int32)
        tape.cells = np.array(self.world.grid.removed, np.int32)
        packets = []
        for k, (store, kind) in enumerate(
            ((log.parcels, PARCEL), (log.marrow, MARROW), (log.pore, MARROW))
        ):
            fresh = store[self.sent[k] :]
            self.sent[k] = len(store)
            packets.append(np.concatenate(fresh) if fresh else np.empty(0, kind))
        trial.pore = np.concatenate((trial.pore, packets[2]))
        part = rows.copy()
        for key in ("parcel_end", "marrow_end", "pore_end"):
            part[key] -= old[key][-1] if len(old) else 0
        return Trial(self.world, part, *packets, [], trial.summary)


def _write(target, start, values):
    part = wp.array(values, dtype=target.dtype, device=target.device)
    wp.copy(target, part, dest_offset=start, count=len(values))


class LiveRun(ChamberRun):
    """A pressure run whose cut is still being made."""

    def __init__(self, machine, *, horizon_s=30.0, packets=PACKETS, **settings):
        self.machine = machine
        self.room = packets
        self.horizon_us = round(horizon_s * 1.0e6)
        self.issued = self.raw_count = 0
        self.meters = []
        super().__init__(machine.tape, **settings)

    def _discharge(self, source):
        """Room for the packets. Unreleased ones wait behind every horizon."""
        n = self.room
        self.travel = []
        return Source(
            np.full(n, UNRELEASED_S),
            np.zeros((n, 3)),
            np.zeros((n, 3)),
            np.ones(n),
            np.full(n, 1000.0),
            np.zeros(n),
            np.zeros(n, np.int32),
        )

    def _timeline(self):
        self._clock()
        self.total = self.horizon_us
        self.tip0 = self.machine.start - TOP
        if abs(self.tip0[2] - RADIUS) < 1.0e-9:
            self.tip0[2] = RADIUS

    def rotor(self):
        if not len(self.tape.trial.samples):
            return tuple(self.tip0), self.machine.spindle
        return super().rotor()

    def _milestones(self):
        """Latest stage ends so far. A restarted spindle takes them back."""
        self._progress()
        s = self.tape.trial.samples
        n = len(s)
        w = self.tape.trial.world
        self.through_tick = (
            None
            if w.through is None
            else int(np.searchsorted(self.seconds, w.through["time_s"]))
        )
        turning = np.flatnonzero(s["next_rpm"] > 0.0)
        first = int(turning[-1]) + 1 if turning.size else 0
        self.off_tick = self.clear_tick = None
        self.tape.wash_tick = LATER
        if first >= n:
            self.off_s = self.cleared_s = None
            return
        self.off_tick = first + 1
        driven = (s["set_rpm"] == 0.0) & (s["rpm"] == 0.0) & s["requested_mm_s"].any(1)
        leaves = first + np.flatnonzero(driven[first:])
        if leaves.size:
            self.tape.wash_tick = k = int(leaves[0])
            inside = np.flatnonzero(s["tip_mm"][k - 1 :, 2] - TOP[2] < RADIUS)
            last = k - 1 + (int(inside[-1]) + 1 if inside.size else 0)
            self.clear_tick = last + 1 if last < n else None

    def _moving(self):
        return self.rotor()[1] == 0.0 and super()._moving()

    def extend(self, part):
        """Take over the new samples, openings and packets of the cut."""
        self._clock()
        self._milestones()
        m = self.motion
        m.times = self.times
        m.xyz = np.vstack((self.tip0, self.tape.trial.samples["tip_mm"] - TOP))
        m.gates = np.unique(self.tape.unsealed)
        raw = self._release(part)
        if len(raw.time_s):
            self._issue(raw)

    def _release(self, part):
        """Packets that this part of the cut hands to the liquid."""
        return release(part)

    def _issue(self, raw):
        r = self.resolution
        self.raw_count += len(raw.time_s)
        sites = subdivide(
            outlets(self.tape, raw), r.pitch, max_extinction_mm2=r.max_extinction_mm2
        )
        new = discharge(self.tape, sites, r.outlet_mm, first=self.issued)
        a = self.issued
        b = a + len(new.time_s)
        cloud, packing = self.cloud, self.packing
        weight = np.ceil(new.volume_mm3 * packing.scale).astype(np.int64)
        if b > self.room:
            raise ValueError("More powder than this model can follow, cut less bone")
        if (
            np.any(np.abs(new.position_mm) >= np.abs(self.fluid.box.lower))
            or weight.max() > CAP
        ):
            raise ValueError("Release outside the chamber or above a cell's capacity")
        for f in fields(new):
            getattr(self.source, f.name)[a:b] = getattr(new, f.name)
        for target, values in (
            (cloud.position, new.position_mm),
            (cloud.velocity, new.velocity_mm_s),
            (cloud.release_us, np.rint(new.time_s * 1.0e6)),
            (
                cloud.material,
                np.column_stack((new.diameter_mm, new.density, new.critical_pa)),
            ),
            (packing.weight, weight),
            (packing.concentration.phase, new.phase),
        ):
            _write(target, a, values)
        for meter in self.meters:
            # The half used by the sampling diagnostic is drawn part by part.
            half = np.zeros(b - a, np.int32)
            order = np.random.default_rng((SEED, a)).permutation(b - a)
            half[order[: (b - a + 1) // 2]] = 1
            meter.selected[a:b] = half
            _write(meter.mask, a, half)
            _write(meter.area, a, meter.sections(new))
        self.issued = b

    def advance(self, until, command, *, blind=False):
        if command.drill_stop:
            raise ValueError("Hold the arm with a motion command")
        if round(until * 1.0e6) > self.machine.elapsed_us:
            raise ValueError("The cut has not reached this time")
        super().advance(until, command, blind=blind)


class Entry(bleed.Entry):
    """10 Hz commands for the arm, the tube and the reservoir together."""

    def __init__(self, machine, *, sensor=False, build=LiveRun, **settings):
        settings.setdefault("resolution", bleed.DEFAULT_ACCESS)
        self.machine = machine
        self.bath = build(machine, **settings)
        self.sensor = sensor
        self.meter = Aperture(self.bath.cloud)
        self.bath.meters.append(self.meter)
        self.path = PathLength(self.bath.blood, self.meter)
        self.action = bleed.Control()
        self.reading = observe(self.meter, self.path)
        self.tau = self.meter.tau.numpy() / FACTOR

    def step(self, command, motion):
        """Advance everything by one policy interval.

        `motion` is a `Motion`, or an iterator with one arm action per tick.
        """
        b = self.bath
        if self.done or not isinstance(command, bleed.Control) or command.drill_stop:
            raise ValueError("Expected a tube command and an arm command")
        if isinstance(motion, Motion):
            motion = motion(self.machine.world)
        if not command.hemostasis:
            until = min(b.elapsed_us + bleed.PERIOD_US, b.total)
            b.extend(self.machine.run(until, motion))
        return super().step(command)
