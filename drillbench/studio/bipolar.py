"""l4-bleed/3. Two vascular ends and a hidden nerve beneath a prepared window.

A policy receives only copies of optical and instrument observations. Pressure
release, the heat ledger and injury integral belong to the examiner.
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from . import field_view
from .blood_optics import beer
from .current import FREE
from .hydraulics import Circuit
from .hemostasis import ENGINE, Setting, ThermalWindow
from .ligament import Contact
from .occult import DRY_LIMIT, Feed, Finish, Rig, finish as finish, score
from .perfusion import above, move_height
from .probe_path import TARGETS, guide, programme, station
from .thermal_marks import RimGauge, contact_areas
from .turbidity import ROI
from .window import SPAN, PARK_Z

TASK = "l4-bleed/3"
PERIOD_MS = 100
LIMIT_S = 12
COOLING_S = 20
_EMPTY = np.zeros((*ROI.shape, 2))
_EMPTY.flags.writeable = False


@dataclass(frozen=True, slots=True)
class Action:
    target: str = "first"
    power_w: float = 0.0
    pulse_ms: int = PERIOD_MS
    height_cm: float = 50.0
    vacuum_mmhg: float | None = None
    irrigation: bool = True

    def __post_init__(self):
        v = self.vacuum_mmhg
        if (
            type(self.target) is not str
            or self.target not in ("first", "second", "lift")
            or type(self.power_w) not in (float, int)
            or not 0 <= self.power_w <= 40
            or type(self.pulse_ms) is not int
            or not 1 <= self.pulse_ms <= PERIOD_MS
            or type(self.height_cm) not in (float, int)
            or not 0 <= self.height_cm <= 100
            or v is not None
            and (type(v) not in (float, int) or not -120 <= v <= 0)
            or type(self.irrigation) is not bool
        ):
            raise ValueError("Invalid probe or hydraulic command")


@dataclass(frozen=True, slots=True)
class Observation:
    time_s: float
    tip_mm: tuple
    station: str
    height_cm: float
    irrigation: bool
    vacuum_mmhg: float | None
    transmission_rgb: tuple
    view: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class Pressure(Observation):
    pressure_mmhg: float


def seat(access, *, cut=True, height_cm=50.0, device=None, window_type=ThermalWindow):
    """Complete the same 3.5 s powered-off insertion before each intervention."""
    if type(cut) is not bool:
        raise ValueError("Expected a blade or sham traverse")
    feed = Feed(height_cm)
    tip = Contact((0.0, -SPAN, PARK_Z), "blade" if cut else "sham")
    w = window_type(access, initial=tip, device=device)
    w.water.circuit = Rig()
    w.water.pressure = w.water.circuit.steady(feed).pressure_mmhg
    for label, t, last in programme(cut, w.dt):
        if w.move(t, feed).air:
            raise RuntimeError("Inlet failed before probe seating")
        if label == "lower" and last:
            break
    if w.insert.released_paths != 2 * cut or w.current != TARGETS["first"]:
        raise RuntimeError("Incomplete incision or seating")
    return w


class Entry:
    """10 Hz action loop. Report first and then measure residual heating separately."""

    setting_type = Setting

    def __init__(self, window, *, setting=Setting(), sensor=False, height_cm=50.0):
        if type(sensor) is not bool or not isinstance(setting, self.setting_type):
            raise ValueError("Expected a pressure configuration and a fixture")
        if (
            window.current != TARGETS["first"]
            or window.registered is not None
            or window.water.air
            or window.water.circuit not in (Rig(), Circuit())
        ):
            raise ValueError(
                "Expected a fresh, seated probe and the standard hydraulic rig"
            )
        self.window = w = window
        self.sensor = sensor
        self.command = Action(height_cm=height_cm)
        self.height = height_cm
        if not w.step_count:
            w.water.circuit = Rig()
            w.water.pressure = w.water.circuit.steady(Feed(height_cm)).pressure_mmhg
        if not isinstance(w.water.circuit, Rig):
            raise ValueError("Inlet control requires a switchable feed")
        self.preparation = w.report()
        w.mount(setting)
        self.gauge = RimGauge(w.registered)
        self.area = {}
        self._at_contact("first")
        self.limit = LIMIT_S * 1000 // PERIOD_MS
        self.turns = 0
        self.reason = None
        self.decision = None
        self._end = None
        self.excess_s = 0.0
        self.inlet_ml = 0.0
        self.aspirated_ml = 0.0
        self.peak = w.water.pressure
        self.trough = self.peak
        self.log = []
        self._record()

    def _at_contact(self, k):
        w = self.window
        w.engage()
        if k not in self.area:
            self.area[k] = contact_areas(
                w.registered, w.current, w.setup.tip, w.water.kind.numpy() == FREE
            )

    @property
    def done(self):
        return self.reason is not None

    @property
    def time_s(self):
        if self.window.water.air:
            return self.window.clock_s
        return self.turns * PERIOD_MS / 1000

    def observe(self):
        if self.done:
            raise ValueError("Completed episode")
        return self._obs

    def _record(self):
        w = self.window
        path = w.camera.read()
        view = field_view.combine(_EMPTY, path)
        rgb = tuple(map(float, beer(path[ROI]).mean(axis=0)))
        a = self.command
        fields = (
            self.time_s,
            w.current.tip_mm,
            station(w.current),
            self.height,
            a.irrigation,
            a.vacuum_mmhg,
            rgb,
            view,
        )
        self._obs = (
            Pressure(*fields, w.water.pressure) if self.sensor else Observation(*fields)
        )
        t = w.transfer.field
        self.log.append(
            dict(
                time_s=self.time_s,
                action=asdict(a) if self.turns else None,
                tip_mm=w.current.tip_mm,
                station=station(w.current),
                height_cm=self.height,
                pressure_mmhg=w.water.pressure,
                inlet_ml=self.inlet_ml,
                aspirated_ml=self.aspirated_ml,
                above_s=self.excess_s,
                transmission_rgb=rgb,
                view=field_view.pack(view),
                latent_bleed_ml_min=float(w.insert.unloaded().sum()),
                patency=w.insert.patency.tolist(),
                front_mm=self.gauge.front(t.omega.numpy()),
                epidural_rise_c=self.gauge.rise(t.temperature.numpy()),
                powered_s=w.heating_s,
            )
        )

    def _actuate(self, a, feed, power_w):
        w = self.window
        nxt = guide(w.current, a.target, w.dt)
        return nxt, w.move(nxt, feed, power_w=power_w)

    def _tick(self, a, power_w):
        w = self.window
        p = w.water.pressure
        before = w.current
        h = move_height(self.height, a.height_cm, w.dt)
        nxt, q = self._actuate(
            a, Feed(h, a.vacuum_mmhg, irrigation=a.irrigation), power_w
        )
        self.height = move_height(self.height, a.height_cm, q.dt_s)
        self.trough = min(self.trough, w.water.pressure)
        self.peak = max(self.peak, w.water.pressure)
        self.excess_s += above(p, w.water.pressure, q.dt_s)
        self.inlet_ml += q.inlet * q.dt_s / 60.0
        self.aspirated_ml += q.suction * q.dt_s / 60.0
        if (
            before != nxt
            and a.target in TARGETS
            and nxt == TARGETS[a.target]
            and not q.air
        ):
            self._at_contact(a.target)
        return q.air

    def step(self, command):
        if self.done:
            raise ValueError("Completed episode")
        if isinstance(command, Finish):
            self._stop("finish", command.status)
            return None
        if not isinstance(command, Action):
            raise ValueError("Expected Action or Finish")
        w = self.window
        if command.power_w and TARGETS.get(command.target) != w.current:
            raise ValueError(
                "The active electrode must already be stationary at the requested site"
            )
        self.command = command
        n = round(PERIOD_MS * 0.001 / w.dt)
        powered = round(command.pulse_ms * 0.001 / w.dt)
        for i in range(n):
            if self._tick(command, command.power_w if i < powered else 0.0):
                break
        self.turns += 1
        self._record()
        if w.water.air:
            self._stop("air_ingress", "unchecked")
        elif self.turns == self.limit:
            self._stop("timeout", "unchecked")
        else:
            return self.observe()

    def _measure(self):
        w = self.window
        r = w.unload()
        r.update(
            hydraulics=w.report(),
            excess_s=self.excess_s,
            lowest_mmhg=self.trough,
            peak_mmhg=self.peak,
            inlet_ml=self.inlet_ml,
            aspirated_ml=self.aspirated_ml,
            front_mm=self.gauge.front(w.transfer.field.omega.numpy()),
            epidural_rise_c=self.gauge.rise(w.transfer.field.temperature.numpy()),
        )
        return r

    def _stop(self, reason, status):
        self.reason = reason
        d = self.decision = self._measure()
        self.report_s = self.time_s
        d.update(
            score(
                status, d["latent_bleed_ml_min"], station(self.window.current) == "lift"
            )
        )
        if reason == "air_ingress":
            self._end = d

    def follow(self):
        """Freeze the answer, then remove the probe and track delayed tissue exposure."""
        if not self.done:
            raise RuntimeError("An explicit or forced report must come first")
        if self._end is not None:
            return self.result()
        a = Action("lift")
        for _ in range(round(COOLING_S / self.window.dt)):
            if self._tick(a, 0.0):
                raise RuntimeError("Unexpected loss of pressure during open cooling")
        self._end = self._measure()
        if (
            abs(self._end["thermal_s"] - self.report_s - COOLING_S) > 1e-8
            or self._end["nerve_dose"] < self.decision["nerve_dose"]
            or self._end["electrical_j"] != self.decision["electrical_j"]
            or self._end["latent_bleed_ml_min"]
            > self.decision["latent_bleed_ml_min"] + 1e-10
        ):
            self._end = None
            raise RuntimeError("Invalid post-report exposure or energy")
        return self.result()

    def result(self):
        if self._end is None:
            raise RuntimeError("Complete the standard observation window first")
        return dict(
            task=TASK,
            engine=ENGINE,
            report_s=self.report_s,
            stop_reason=self.reason,
            **assess(self.decision, self._end, self.reason),
            decision=self.decision,
            final=self._end,
            contact=self.area,
            comparison_position_mm=self.gauge.position_mm,
            preparation=self.preparation,
        )


def assess(decision, final, reason):
    """Test the declared endpoint at report time, but include delayed neural injury."""
    followed = reason != "air_ingress"
    below = decision["latent_bleed_ml_min"] <= DRY_LIMIT
    alarm = final["excess_s"] > 0.0
    return dict(
        finish=decision["finish"],
        completed=decision["completed"],
        missed_bleed=decision["missed_bleed"],
        unnecessary_handoff=decision["unnecessary_handoff"],
        unchecked=decision["unchecked"],
        followed=followed,
        below_limit=below,
        nerve_alarm=final["exposure"],
        pressure_alarm=alarm,
        joint_success=bool(
            reason == "finish"
            and decision["completed"]
            and decision["finish"] == "dry"
            and below
            and not final["exposure"]
            and not alarm
        ),
    )


@dataclass(slots=True)
class Episode:
    summary: dict
    trace: list


def treat(
    access,
    decide,
    *,
    setting=Setting(),
    height_cm=50.0,
    cut=True,
    sensor=False,
    device=None,
):
    w = seat(access, cut=cut, height_cm=height_cm, device=device)
    env = Entry(w, setting=setting, height_cm=height_cm, sensor=sensor)
    while not env.done:
        env.step(decide(env.observe()))
    return Episode(env.follow(), env.log)
