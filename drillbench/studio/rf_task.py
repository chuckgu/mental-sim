"""l4-bleed/3 on the electrically driven window. Same prepared approach,
10 Hz sense/command clock, terminal unloading and delayed dose as the pilot.
"""

from dataclasses import dataclass
import math
import numpy as np

from ..engine import wp
from . import bipolar as pilot
from .current import FREE
from .field_view import COUNTS, dark_fraction
from .occult import Finish
from .probe_path import TARGETS, guide
from .rf_window import ENGINE, RFWindow, Parameters
from .window import MAX_SPEED, PROBE


@dataclass(frozen=True, slots=True)
class Command(pilot.Action):
    closure_mm: float = 0.0

    def __post_init__(self):
        pilot.Action.__post_init__(self)
        d = self.closure_mm
        if (
            type(d) not in (float, int)
            or not 0 <= d <= PROBE
            or self.target == "lift"
            and (d or self.power_w)
        ):
            raise ValueError("Invalid command for an RF contact")


@dataclass(frozen=True, slots=True)
class Observation(pilot.Observation):
    closure_mm: float
    shape: str


@dataclass(frozen=True, slots=True)
class Pressure(Observation):
    pressure_mmhg: float


def trajectory(current, height, a, dt):
    """Release before lifting. Hold the actual position during any pressure stroke."""
    seated = TARGETS.get(a.target) == current
    if not seated and not height:
        return guide(current, a.target, dt), 0.0
    target = a.closure_mm if seated else 0.0
    difference = target - height
    step = MAX_SPEED * dt
    h = (
        target
        if abs(difference) <= step + 1e-12
        else height + math.copysign(step, difference)
    )
    return current, h


def pressure_report(bounds, views):
    """Apply the unchanged four-frame rule to optical observations only."""
    cells = int(np.count_nonzero(COUNTS))
    counts = [round(cells * dark_fraction(v)) for v in views]
    return bounds.decide(counts)


@wp.kernel
def _peak(
    kind: wp.array3d(dtype=int),
    temp: wp.array3d(dtype=wp.float64),
    shift: int,
    xyz: wp.array(dtype=wp.vec3i),
    track: int,
    out: wp.array(dtype=wp.float64),
):
    p = xyz[wp.tid()]
    i = p[0]
    j = p[1]
    k = p[2]
    if kind[i, j, k] == FREE:
        wp.atomic_max(out, track, temp[i, j, k + shift])


class Shell:
    """Instrument-only liquid thermometer at 1 mm from the ball surface."""

    def __init__(self, w):
        box = w.water.box
        self.sites = {}
        self.high = wp.zeros(2, dtype=wp.float64, device=w.water.device)
        for i, (tag, centre) in enumerate(TARGETS.items()):
            dist = np.sqrt(
                sum((x - c) ** 2 for x, c in zip(box.xyz, centre.tip_mm, strict=True))
            )
            near = abs(dist - PROBE - 1.0) <= box.pitch / 2
            xyz = np.argwhere(near).astype(np.int32)
            self.sites[tag] = (i, wp.array(xyz, dtype=wp.vec3i, device=w.water.device))

    def read(self, w, tag):
        i, xyz = self.sites[tag]
        t = w.transfer
        wp.launch(
            _peak,
            len(xyz),
            [w.water.kind, t.field.temperature, t.pad, xyz, i, self.high],
            device=w.water.device,
        )

    def values(self):
        return tuple(float(z) if z > 0 else None for z in self.high.numpy())


class Entry(pilot.Entry):
    """Policy state does not contain the thermal field, conductance or true root gap."""

    setting_type = Parameters

    def __init__(self, window, *, setting=Parameters(), sensor=False, height_cm=50.0):
        if not isinstance(window, RFWindow):
            raise TypeError("Expected an electrically driven window")
        self.shell = Shell(window)
        self.active_s = 0.0
        self.active_inlet_ml = 0.0
        self.active_positions = [0.0, 0.0]
        super().__init__(window, setting=setting, sensor=sensor, height_cm=height_cm)

    def _at_contact(self, k):
        self.window.engage()
        self.area[k] = dict(centre_mm=TARGETS[k].tip_mm)

    def _actuate(self, a, feed, power_w):
        w = self.window
        nxt, h = trajectory(w.current, w.closure_mm, a, w.dt)
        q = w.move(nxt, feed, power_w=power_w, closure_mm=h)
        if power_w and q.dt_s > 0.0:
            self.shell.read(w, a.target)
            self.active_s += q.dt_s
            self.active_positions[0 if a.target == "first" else 1] += q.dt_s
            self.active_inlet_ml += q.inlet * q.dt_s / 60.0
        return nxt, q

    def step(self, command):
        if isinstance(command, Command):
            if command.power_w and command.closure_mm != self.window.closure_mm:
                raise ValueError("Set the closure before applying power")
        elif not isinstance(command, Finish):
            raise ValueError("Expected RF command or finish")
        return super().step(command)

    def _record(self):
        super()._record()
        o = self._obs
        w = self.window
        fields = (
            o.time_s,
            o.tip_mm,
            o.station,
            o.height_cm,
            o.irrigation,
            o.vacuum_mmhg,
            o.transmission_rgb,
            o.view,
            w.closure_mm,
            w.setup.shape,
        )
        self._obs = (
            Pressure(*fields, o.pressure_mmhg) if self.sensor else Observation(*fields)
        )
        self.log[-1].update(
            closure_mm=w.closure_mm,
            shape=w.setup.shape,
            liquid_peak_c=self.shell.values(),
            electrical_j=w.transfer.field.input_j,
        )

    def _measure(self):
        r = super()._measure()
        r.update(
            liquid_peak_c=self.shell.values(),
            site_time_s=tuple(self.active_positions),
            on_inlet_ml_min=60 * self.active_inlet_ml / self.active_s
            if self.active_s
            else None,
        )
        return r

    def result(self):
        r = super().result()
        r["engine"] = ENGINE
        return r


def start(
    access, *, cut=True, setting=Parameters(), sensor=False, height_cm=50.0, device=None
):
    w = pilot.seat(
        access, cut=cut, height_cm=height_cm, device=device, window_type=RFWindow
    )
    return Entry(w, setting=setting, sensor=sensor, height_cm=height_cm)
