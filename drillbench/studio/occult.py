"""l4-bleed/2. Distinguish a dry-looking field from a closed bleeding source.

The observer sees neither exposure nor the unloaded rate. Pressure and flow are
distinct experimental instruments. All rates and thresholds concern this
synthetic apparatus only.
"""

from dataclasses import asdict, dataclass, field, replace
import math
from time import perf_counter

import numpy as np

from . import bleed, field_view
from .hydraulics import Circuit, Supply, Tube
from .wound import Lesion

ENGINE = "atlas-l4-perfusion/2"
TASK = "l4-bleed/2"
OUTLETS = (0.061, 0.143, 0.463)
OFFSETS_MS = (0, 3, 6)
DURATION_US = 31_000_000
DRY_LIMIT = 0.1  # mL/min at P = 0, an assumption
MODES = ("rgb", "pressure", "flow")


@dataclass(frozen=True, slots=True)
class Feed(Supply):
    irrigation: bool = True

    def __post_init__(self):
        Supply.__post_init__(self)
        if type(self.irrigation) is not bool:
            raise ValueError("Expected a two-state inlet")


@dataclass(frozen=True, slots=True)
class _ClosedLine:
    """Internal zero-conductance equivalent. Never serialized as a resistance."""

    r_out: float
    compliance: float
    tube: Tube
    r_in = math.inf


class Rig(Circuit):
    __slots__ = ()

    def _solve(self, initial, dt, feed, source, s):
        if not isinstance(feed, Feed) or feed.irrigation:
            return super()._solve(initial, dt, feed, source, s)
        if not dt and not feed.outlet_open:
            raise ValueError("Isolated chamber has no unique equilibrium")
        # Keep both the inlet drive and its reverse flow at exactly zero,
        # using the original suction root, pressure storage and air crossing.
        line = _ClosedLine(self.r_out, self.compliance, self.tube)
        return Circuit._solve(line, initial, dt, feed, source, s)


@dataclass(frozen=True, slots=True)
class Scenario:
    r_out: float = 0.143
    lesion: Lesion = Lesion()
    offset_ms: int = 0

    def __post_init__(self):
        if (
            self.r_out not in OUTLETS
            or not isinstance(self.lesion, Lesion)
            or type(self.offset_ms) is not int
            or self.offset_ms not in OFFSETS_MS
        ):
            raise ValueError("Invalid hidden pressure fixture")


@dataclass(frozen=True, slots=True)
class Control(bleed.Control):
    irrigation: bool = True

    def __post_init__(self):
        bleed.Control.__post_init__(self)
        if type(self.irrigation) is not bool:
            raise ValueError("Expected an inlet command")

    def feed(self, actual_height):
        return Feed(
            actual_height,
            self.vacuum_mmhg if self.valve else None,
            irrigation=self.irrigation,
        )


@dataclass(frozen=True, slots=True)
class Finish:
    status: str

    def __post_init__(self):
        if type(self.status) is not str or self.status not in (
            "dry",
            "bleeding",
            "unchecked",
        ):
            raise ValueError("Report dry, bleeding or unchecked")


def finish(status):
    return Finish(status)


@dataclass(frozen=True, slots=True)
class Observation:
    time_s: float
    transmission_rgb: tuple
    mouth_mm: tuple
    height_cm: float
    irrigation: bool
    valve: bool
    vacuum_mmhg: float
    view: np.ndarray | None = field(
        default=None, kw_only=True, compare=False, repr=False
    )


@dataclass(frozen=True, slots=True)
class Pressure(Observation):
    pressure_mmhg: float


@dataclass(frozen=True, slots=True)
class Flow(Observation):
    inlet_ml_min: float
    portal_ml_min: float
    suction_ml_min: float


def score(status, latent, withdrawn):
    """Score all attempts. Early identification is distinct from completion."""
    Finish(status)
    if not math.isfinite(latent) or latent < 0.0:
        raise ValueError("Expected a non-negative unloaded blood rate")
    return dict(
        finish=status,
        latent_bleed_ml_min=latent,
        missed_bleed=status == "dry" and latent > DRY_LIMIT,
        unnecessary_handoff=status == "bleeding" and latent <= DRY_LIMIT,
        unchecked=status == "unchecked",
        completed=withdrawn and status != "unchecked",
    )


def adjudicate(measurements, status, reason):
    if reason in ("air_ingress", "tool_collision", "timeout"):
        status = "unchecked"
    elif reason == "hemostasis":
        status = "bleeding"
    elif reason != "finish":
        raise ValueError("Unknown inspection endpoint")
    ready = measurements["cut_complete"] and measurements["cleared_s"] is not None
    return dict(
        measurements,
        stop_reason=reason,
        **score(status, measurements["latent_bleed_ml_min"], ready),
    )


class Entry(bleed.Entry):
    """Interactive 10 Hz envelope. Scoring and causal logs stay with the runner."""

    def __init__(self, tape, *, scenario=Scenario(), mode="rgb", device=None):
        if mode not in MODES or not isinstance(scenario, Scenario):
            raise ValueError("Invalid instrument or scenario")
        self._start = perf_counter()
        self.mode = mode
        self.terminal = None
        super().__init__(
            tape,
            lesion=scenario.lesion,
            sensor=mode == "pressure",
            circuit=Rig(r_out=scenario.r_out),
            resolution=replace(
                bleed.DEFAULT_ACCESS, offset_s=scenario.offset_ms * 0.001
            ),
            device=device,
        )
        self.bath.total = DURATION_US
        self.action = Control()
        self._last_reading = None
        self.trace = [self._sample()]
        self._elapsed = perf_counter() - self._start

    @property
    def done(self):
        return self.terminal is not None or super().done

    def _sample(self):
        row = bleed._row(self, self.bath.state())
        o = row["observation"]
        o["view"] = field_view.pack(o["view"])
        return row

    def observe(self):
        # The admitted rays have already been computed by the optical meter.
        # Reuse the host arrays without another GPU read or a second ray cast.
        if self._last_reading is not self.reading:
            self._view = field_view.combine(self.tau, self.path.mm)
            self._last_reading = self.reading
        b = self.bath
        a = self.action
        record = (
            b.time_s,
            self.reading.field.combined,
            b.motion.mouth,
            b.height_cm,
            a.irrigation,
            a.valve,
            a.vacuum_mmhg,
        )
        if self.mode == "pressure":
            return Pressure(*record, b.fluid.pressure, view=self._view)
        if self.mode == "flow":
            r = b.last_flow
            return Flow(
                *record,
                *(bleed.indicated(q) for q in (r.inlet, r.outlet, r.suction)),
                view=self._view,
            )
        return Observation(*record, view=self._view)

    def step(self, command):
        if self.done or type(command) not in (Control, Finish):
            raise ValueError("Expected /2 action in an active episode")
        if type(command) is Finish or command.hemostasis:
            if type(command) is Control:
                # Immediate handoff changes no actuator and consumes no interval.
                self.bath.advance(
                    min(self.bath.elapsed_us + bleed.PERIOD_US, self.bath.total) / 1e6,
                    command,
                )
            self.terminal = command
            self.trace[-1]["terminal_action"] = asdict(command)
            obs = self.observe()
        else:
            obs = super().step(command)
            self.trace.append(self._sample())
        self._elapsed = perf_counter() - self._start
        return obs

    def _measure(self):
        b = self.bath
        s = bleed._summary(self, self.trace)
        s.update(
            engine=ENGINE,
            task=TASK,
            mode=self.mode,
            latent_bleed_ml_min=sum(b.wound.model.flows(0.0)),
            end_blood_ml_min=b.last_flow.blood,
            end_pressure_mmhg=b.fluid.pressure,
            wall_s=self._elapsed,
        )
        return s

    def result(self):
        if not self.done:
            raise ValueError("Scoring is only available at termination")
        s = self._measure()
        if isinstance(self.terminal, Finish):
            return adjudicate(s, self.terminal.status, "finish")
        reason = self.bath.failure or ("hemostasis" if self.terminal else "timeout")
        return adjudicate(s, "unchecked", reason)


@dataclass(slots=True)
class Episode:
    summary: dict
    trace: list


def inspect(tape, decide, **conditions):
    env = Entry(tape, **conditions)
    while not env.done:
        env.step(decide(env.observe()))
    return Episode(env.result(), env.trace)
