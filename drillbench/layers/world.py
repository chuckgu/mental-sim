"""Action interface for a coupled, simulated robot, tissue patch and dye circuit."""

from functools import lru_cache

import numpy as np

from ..spine.arm import Arm, build_model
from . import TAGS
from .patch import Patch
from .physics import Tissue

PROGRAMS = (
    "sham",
    "incise",
    "heat",
    "rinse",
    "intact",
    "divided",
    "guard",
    "muscle",
    "central",
)
STEPS = 56
HOME = np.array([2.65, 0.0, 2.55])
PARAMS = {"base": (0.0, 1.0), "high": (0.22, 0.72), "low": (-0.22, 1.32)}
THRESHOLD = 0.52
robot = lru_cache(maxsize=1)(build_model)


def programme(name, k):
    if name not in PROGRAMS or not 0 <= k <= STEPS:
        raise ValueError("Program")
    cut = name not in ("sham", "intact", "muscle", "central")
    if k <= 21:
        keys = [
            (0, *HOME),
            (4, 2.65, 0, 0.34),
            (16, -2.65, 0, 0.34),
            (19, -2.65, 0, 2.20),
            (21, -1.46, 0, 2.55),
        ]
        mode = "blade" if cut and 4 <= k <= 16 else "sham"
    elif name in ("intact", "divided", "guard", "central"):
        x = 0.9 if name == "central" else -1.8
        keys = [
            (21, -1.46, 0, 2.55),
            (26, x, 0, 1.65),
            (40, x, 0, -1.74),
            (46, x + 0.92, 0, -1.85),
            (54, x + 0.92, 0, 2.6),
        ]
        mode = "probe"
    elif name == "muscle":
        keys = [
            (21, -1.46, 0, 2.55),
            (26, -1.5, 0, 3.13),
            (37, -3.87, 0, 3.13),
            (43, -3.87, 0, 3.13),
            (52, -1.5, 0, 3.13),
        ]
        mode = "probe"
    else:
        keys = [
            (21, -1.46, 0, 2.55),
            (26, -1.38, 0, 1.38),
            (41, -1.38, 0, 1.38),
            (48, -1.38, 0, 2.60),
        ]
        mode = name if 27 <= k <= 41 and name in ("heat", "rinse") else "probe"
    t, *dims = np.transpose(keys)
    return np.array([np.interp(k, t, d) for d in dims]), mode


class World:
    def __init__(
        self,
        code="111",
        name="divided",
        variant="base",
        lag=0,
        *,
        nonlinear=True,
        dt=0.004,
        threshold=THRESHOLD,
    ):
        if (
            name not in PROGRAMS
            or variant not in PARAMS
            or lag not in (0, 1)
            or dt not in (0.002, 0.004)
        ):
            raise ValueError("Scenario")
        self.p = Patch(code, *PARAMS[variant], nonlinear=nonlinear)
        self.w = Tissue(self.p)
        self.arm = Arm(robot(), self.p.center + HOME)
        self.k = 0
        self.force = np.zeros(3)
        self.name = name
        self.variant = variant
        self.lag = lag
        self.dt = dt
        self.mode = "sham"
        self.target = HOME.copy()
        self.pending = (HOME.copy(), self.mode)
        self.alarm = None
        self.threshold = threshold
        self.saved = []
        self.peak = 0.0
        self.maximum = np.zeros(4)
        self.maxima = dict(strain=0.0, flow=0.0, heat=0.0, root_heat=0.0, gap=0.0)
        self.work = 0.0
        self.low = HOME[2]
        # Allow the prestretched sheet to settle before any instrument moves.
        for _ in range(round(0.5 / dt)):
            self.w.step(HOME, "sham", dt)
        self.w.elapsed = 0.0
        self.w.max_root = 0.0
        self.saved.append(self.record())

    @property
    def tip(self):
        return self.arm.tip - self.p.center

    def record(self):
        w = self.w
        c = w.circuit
        t = self.tip
        mag = np.linalg.norm(self.force)
        return dict(
            step=self.k,
            time=self.k / 10,
            mode=self.mode,
            x=t[0],
            y=t[1],
            z=t[2],
            force=mag,
            root_load=w.last[4],
            dura_load=w.last[3],
            protected=w.last[3] + w.last[4],
            **{tag: w.motion(i) for i, tag in enumerate(TAGS)},
            strain=w.last[7],
            cut=int((w.active == 0).sum()),
            gap=float(w.opening().max()),
            pipes=int(c.gap.sum()),
            flow=c.rate,
            issued=c.issued,
            active=c.mass,
            drained=c.drained,
            heat=w.temp.max(),
            root_heat=w.temp[self.p.maps[1]].max(),
            sealed=float(c.seal.max()),
            alarm=self.alarm,
            peak_root=w.max_root,
            peak_force=self.peak,
            peak_protected=w.max_load,
            minimum_z=self.low,
            work=self.work,
            hydraulic_error=c.balance,
            mass_error=abs(c.issued - c.mass - c.drained),
            thermal_error=w.heat_balance,
        )

    def step(self, command=None):
        if self.k >= STEPS:
            raise ValueError("End")
        if command is None:
            command = programme(self.name, self.k + 1)
        end, mode = command
        if self.name == "guard" and self.k >= 22:
            # Sensor input is the last available tool reaction. No tissue labels.
            if self.alarm is None and np.linalg.norm(self.force) > self.threshold:
                self.alarm = self.k
                self.exit_xy = self.pending[0][:2].copy()
            if self.alarm is not None:
                end = np.r_[self.exit_xy, min(2.6, self.pending[0][2] + 0.58)]
                mode = "probe"
        target, self.mode = self.pending if self.lag else (end, mode)
        self.pending = (end.copy(), mode)
        ratio = round(self.dt / 0.002)
        old = self.tip
        for j in range(1, 51):
            pos = self.target + (target - self.target) * (j / 50)
            self.arm.step(pos + self.p.center, self.force)
            if j % ratio == 0:
                t = self.tip
                self.force = self.w.step(t, self.mode, self.dt)
                self.work -= float(self.force @ (t - old))
                old = t
                self.peak = max(self.peak, float(np.linalg.norm(self.force)))
                self.low = min(self.low, t[2])
        self.target = target.copy()
        self.k += 1
        rec = self.record()
        self.maximum = np.maximum(self.maximum, [rec[k] for k in TAGS])
        for key in self.maxima:
            self.maxima[key] = max(self.maxima[key], rec[key])
        self.saved.append(rec)
        return rec
