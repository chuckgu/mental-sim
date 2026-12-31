"""l4-bleed/1. Public 10 Hz observation and private post-trial diagnostics."""

from dataclasses import dataclass, asdict
from time import perf_counter
import math
import hashlib
import numpy as np

from .blood_optics import PathLength, observe, RGB
from .cannula import PORTAL
from .cloud import ASPIRATED
from .hydraulics import Circuit
from .lavage import Run, Snapshot, DEFAULT_ACCESS, recovery
from .perfusion import ChamberRun, Control
from .visibility import Aperture, FACTOR
from .wound import Lesion

BLIND = 0.50
FLOW_STEP = 5.0
GREEN = RGB.index("green")
PERIOD_US = 100_000


@dataclass(frozen=True, slots=True)
class Observation:
    time_s: float
    transmission_rgb: tuple
    inlet_ml_min: float
    portal_ml_min: float
    suction_ml_min: float
    pressure_mmhg: float | None
    mouth_mm: tuple
    height_cm: float
    drill_stopped: bool


def indicated(q):
    return round(q / FLOW_STEP) * FLOW_STEP


@dataclass(slots=True)
class Frame(Snapshot):
    blood: np.ndarray
    pitch_mm: float


class Entry:
    def __init__(
        self,
        tape,
        *,
        lesion=Lesion(),
        sensor=False,
        circuit=Circuit(),
        resolution=DEFAULT_ACCESS,
        jet=None,
        device=None,
    ):
        if type(sensor) is not bool:
            raise ValueError("Select a pressure sensor condition")
        self.bath = ChamberRun(
            tape,
            lesion=lesion,
            circuit=circuit,
            resolution=resolution,
            jet=jet,
            device=device,
        )
        self.sensor = sensor
        self.meter = Aperture(self.bath.cloud)
        self.path = PathLength(self.bath.blood, self.meter)
        self.action = Control()
        self.reading = observe(self.meter, self.path)
        self.tau = self.meter.tau.numpy() / FACTOR

    @property
    def done(self):
        b = self.bath
        return (
            b.hemostasis_s is not None
            or b.failure is not None
            or b.elapsed_us >= b.total
        )

    @property
    def count(self):
        return 1 + (self.bath.total + PERIOD_US - 1) // PERIOD_US

    def observe(self):
        b = self.bath
        r = b.last_flow
        return Observation(
            b.time_s,
            self.reading.field.combined,
            indicated(r.inlet),
            indicated(r.outlet),
            indicated(r.suction),
            b.fluid.pressure if self.sensor else None,
            b.motion.mouth,
            b.height_cm,
            b.rotor()[1] == 0.0,
        )

    def step(self, command):
        if self.done or not isinstance(command, Control):
            raise ValueError("Expected a control in a running trial")
        b = self.bath
        prior = self.reading.field.combined[GREEN]
        b.advance(
            min(b.elapsed_us + PERIOD_US, b.total) / 1e6, command, blind=prior < BLIND
        )
        self.action = command
        if not command.hemostasis:
            layer = b.tape.trial.world.case.lamina
            depth = (
                layer.thickness - layer.shell if b.tick() >= b.tape.wash_tick else None
            )
            self.reading = observe(self.meter, self.path, depth)
            self.tau = self.meter.tau.numpy() / FACTOR
        return self.observe()


def interval(times, values, off, clear):
    """Elapsed from spin-down to the first confirmed clear floor."""
    if clear is None or off is None:
        return None
    d = recovery(times, (0.0 if x is None else x for x in values), clear)
    return None if d is None else clear - off + d


class Program:
    """A public open-loop tube trajectory plus optional RGB feedback.

    Only the planned fixture and the controller's own pause history set the
    motion clock. No access to a cutting tape, held-out pressure or resistance.
    """

    def __init__(self, path, vacuum, respond):
        if path not in ("narrow", "sweep"):
            raise ValueError("Unknown cut path")
        self.start = 17.8 if path == "sweep" else 8.2
        self.amplitude = 1.45 if path == "sweep" else 0.2
        self.setting = Control(
            valve=vacuum is not None, vacuum_mmhg=0.0 if vacuum is None else vacuum
        )
        self.respond = respond
        self.signal = None
        self.lag = 0.0
        self.last = 0.0
        self.holding = False

    def goal(self, t):
        dt = round(t - self.start, 8)
        a = self.amplitude
        if dt < 0.0:
            return (3.0, 0.0, 0.8)
        if dt < 0.2:
            return (0.0, a, 0.7)
        if dt >= 2.0:
            return PORTAL
        y = a * math.cos(math.tau * max(0.0, min(dt, 1.7) - 0.3) / 1.4)
        return (0.0, y, -5.0 if dt < 1.8 else 0.7)

    def __call__(self, o):
        if self.holding:
            self.lag += o.time_s - self.last
        self.last = o.time_s
        loc = self.goal(o.time_s - self.lag)
        red, green, _ = o.transmission_rgb
        if self.respond and self.signal is None and green < 0.90 * red:
            self.signal = o.time_s
        if self.signal is None:
            return Control(
                mouth_mm=loc,
                valve=self.setting.valve,
                vacuum_mmhg=self.setting.vacuum_mmhg,
            )
        # After a red signal, shut the valve and raise the reservoir.
        # Persistent colour loss through 3 s of response triggers referral.
        high = o.pressure_mmhg is not None and o.pressure_mmhg > 35.0
        request = green < 0.90 * red and o.time_s - self.signal >= 3.0 - 1.0e-8
        self.holding = green < BLIND or request
        return Control(
            mouth_mm=loc,
            height_cm=50.0 if high else 60.0,
            drill_stop=self.holding,
            hemostasis=request,
        )


def reference(path, *, vacuum=-40.0, respond=False):
    return Program(path, vacuum, respond)


def _row(s, state):
    b = s.bath
    m = s.meter
    reading = s.reading
    a, c = state.balance(b.source)
    if max(a.relative, c.relative) > 1.0e-6:
        raise RuntimeError("Invalid particle balance")
    tube = b.motion.tool
    h = b.blood.report()
    r = b.last_flow
    mineral, fat = m.roof_volumes(state)
    d = asdict(reading)
    visible = reading.floor.combined[GREEN] if reading.floor else None
    d.update(
        time_s=b.time_s,
        tick=b.tick(),
        action=asdict(s.action),
        observation=asdict(s.observe()),
        actual_rpm=float(b.rotor()[1]),
        mouth_mm=b.motion.mouth,
        contacts=tube.contacts,
        contact_s=tube.contact_s,
        blocked=tube.blocked is not None,
        failed=b.failure is not None,
        pressure_mmhg=b.fluid.pressure,
        height_cm=b.height_cm,
        inlet_ml_min=r.inlet,
        portal_ml_min=r.outlet,
        suction_ml_min=r.suction,
        storage_ml_min=r.storage,
        open_fraction=r.open_fraction,
        seal_mn=r.seal_mn,
        blood_ml_min=r.blood,
        blood_ml=h.released_ml,
        wall_mm2=b.wound.area_mm2,
        vein_open=b.wound.lumen,
        blood_storage_ml=h.storage_ml,
        blood_liquid_ml=h.liquid_ml,
        blood_suction_ml=h.aspirated_ml,
        blood_portal_ml=h.portal_ml,
        blood_reverse_ml=h.reverse_ml,
        water_ml=(b.flux_ml * [-1, 1, 1, 1, -1, -1]).tolist(),
        mineral_mm3=asdict(a),
        marrow_mm3=asdict(c),
        roof_mm3=mineral + fat,
        roof_mineral_mm3=mineral,
        roof_marrow_mm3=fat,
        transmission=reading.field.combined[GREEN],
        floor_visible=visible,
        blind_cutting_s=b.blind_s,
        pressure_above_37_s=b.high_s,
        removed_mm3=float(b.progress[b.tick()]),
    )
    d["floor_haze"] = d["floor_cover"] = d["floor_open"] = None
    if reading.floor:
        bone = b.tape.trial.world.case.lamina
        sight = m.floor_detail(s.tau, bone.thickness - bone.shell)
        d.update(floor_haze=sight.haze, floor_cover=sight.cover, floor_open=sight.open)
    return d


def _summary(s, trace):
    b = s.bath
    result = b.report()
    t = np.array([r["time_s"] for r in trace])

    def average(field):
        a = np.array(field)
        return float(np.trapezoid(a, t) / t[-1]) if t[-1] > 0 else float(a[-1])

    result.update(
        lesion=asdict(b.wound.lesion),
        sensor=s.sensor,
        circuit=asdict(b.fluid.circuit),
        flow_step=FLOW_STEP,
        blind_threshold=BLIND,
        channels=RGB,
        samples=len(trace),
    )
    for medium in ("dust", "blood", "combined"):
        for key, prefix in (("", medium), ("_q1", medium + "_q1")):
            values = [r["field" + key][medium][GREEN] for r in trace]
            floors = [
                r["floor" + key][medium][GREEN] if r["floor" + key] else None
                for r in trace
            ]
            recovered = (
                interval(t, floors, b.off_s, b.cleared_s) if not b.failure else None
            )
            result[prefix + "_recovery_s"] = recovered
            result[prefix + "_end_floor"] = floors[-1]
            result[prefix + "_mean_transmission"] = average(values)
    result.update(
        recovery_s=result["combined_recovery_s"],
        censored=result["combined_recovery_s"] is None,
        end_floor_visible=result["combined_end_floor"],
        mean_transmission=result["combined_mean_transmission"],
        half_mean_transmission=average(
            [r["half_field"]["combined"][GREEN] for r in trace]
        ),
        half_end_floor_visible=trace[-1]["half_floor"]["combined"][GREEN]
        if trace[-1]["half_floor"]
        else None,
    )
    return result


def hydrate(tape, decide, *, capture=False, verify=False, progress=None, **conditions):
    """Execute one policy. Only the frozen Observation crosses the policy boundary."""
    start = perf_counter()
    s = Entry(tape, **conditions)
    b = s.bath
    if capture:
        b.cloud.record_arrivals()
    trace = []
    frames = []
    check = hashlib.sha256()

    def collect():
        p = b.state()
        trace.append(_row(s, p))
        if verify:
            for data in (
                p.position_mm,
                p.status,
                p.changed_us,
                b.fluid.face.numpy(),
                s.tau,
                b.blood.concentration.numpy(),
                b.flux_ml,
            ):
                check.update(np.ascontiguousarray(data))
        if capture:
            take = (p.status < ASPIRATED) | (
                (p.status == ASPIRATED) & (p.changed_us > b.elapsed_us - PERIOD_US)
            )
            ids = np.flatnonzero(take).astype(np.int32)
            frames.append(
                Frame(
                    ids,
                    p.position_mm[ids],
                    p.status[ids].astype("u1"),
                    s.tau.copy(),
                    b.cloud.arrivals(ids[p.status[ids] == ASPIRATED]),
                    b.blood.concentration.numpy().astype(np.float32),
                    b.fluid.box.pitch,
                )
            )
        if progress is not None:
            progress(len(trace), s.count)

    collect()
    while not s.done:
        action = decide(s.observe())
        s.step(action)
        if b.hemostasis_s is None:
            collect()
        else:
            # The referral is a terminal decision at the current sample.
            trace[-1]["terminal_action"] = asdict(action)
    summary = _summary(s, trace)
    if verify:
        summary["trace_digest"] = check.hexdigest()
    summary["wall_s"] = perf_counter() - start
    return Run(tape, b.source, summary, trace, frames)
