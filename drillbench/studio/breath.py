"""A moving base for the mechanical lamina experiment. No images or scoring.

The stock, contact patch and milling history live in specimen coordinates.
The actual MuJoCo state and velocity limits stay in lab coordinates. +z points
out of the bone. Bone motion is a prescribed breath plus a passive response
to the opposite of the burr reaction, solved within the contact iteration.
"""

from dataclasses import dataclass
import math

import numpy as np

from .actuation import inertia_kg
from .servo import BalanceFailure
from .sweep import Sweep, Tick


@dataclass(frozen=True, slots=True)
class Breath:
    """A smooth synthetic inspiratory rise and expiratory fall, both at rest at their ends."""

    excursion_mm: float = 0.0
    phase: float = 0.0
    period_s: float = 5.0
    rise_fraction: float = 1 / 3

    def __post_init__(self):
        if not (
            0 <= self.excursion_mm < math.inf
            and 0 <= self.phase < 1
            and 0 < self.period_s < math.inf
            and 0 < self.rise_fraction < 1
        ):
            raise ValueError(
                "Expected a nonnegative excursion, fractional phase and positive period"
            )

    def _wave(self, t):
        u = (t / self.period_s + self.phase) % 1
        r = self.rise_fraction
        if u < r:
            return 0.5 - 0.5 * math.cos(math.pi * u / r)
        return 0.5 + 0.5 * math.cos(math.pi * (u - r) / (1 - r))

    def displacement(self, t):
        """mm from the registered height, never a signed half-amplitude."""
        return self.excursion_mm * (self._wave(t) - self._wave(0.0))


@dataclass(frozen=True, slots=True)
class Mobility:
    dt: float
    free_mm: float
    compliance: float

    def increment(self, upward_n):
        return self.free_mm - self.compliance * upward_n


@dataclass(slots=True)
class Support:
    """One effective mass on the breathing reference, not one isolated vertebra.

    k in N/mm, m in N s²/mm (kg × 0.001), c in N s/mm. The pressure study
    and the vibration study do not identify this 1–10 N impedance. See
    BREATHING.md for the sources and the explicit extrapolation.
    """

    k: float = 9.27
    mass_kg: float = 0.114
    damping_ratio: float = 0.079
    x: float = 0.0
    v: float = 0.0

    def __post_init__(self):
        if not (
            0 < self.k < math.inf
            and 0 < self.mass_kg < math.inf
            and 0 <= self.damping_ratio < math.inf
            and math.isfinite(self.x)
            and math.isfinite(self.v)
        ):
            raise ValueError("Invalid passive support")

    @property
    def m(self):
        return 0.001 * self.mass_kg

    @property
    def c(self):
        return 2 * self.damping_ratio * math.sqrt(self.m * self.k)

    def energy_nmm(self):
        return 0.5 * (self.m * self.v**2 + self.k * self.x**2)

    def preview(self, dt):
        """Midpoint integration with the *same* contact impulse as the arm."""
        if not 0 < dt < math.inf:
            raise ValueError("Invalid mechanical interval")
        s = 1 / (2 * self.m / dt**2 + self.c / dt + 0.5 * self.k)
        return Mobility(dt, s * (2 * self.m * self.v / dt - self.k * self.x), s)

    def accept(self, step, upward_n):
        dx = step.increment(upward_n)
        self.x += dx
        self.v = 2 * dx / step.dt - self.v


def frame_force(mass, damping, previous_speed, increment, dt):
    """Axial base translation couples to all three arm directions."""
    v = increment / dt
    return -(mass[:, 2] * ((v - previous_speed) / dt) + damping[:, 2] * v)


@dataclass(slots=True)
class Result:
    tick: Tick
    lab_tip: np.ndarray
    bone_mm: float
    yielded_mm: float
    velocity_mm_s: float
    breath_work_nmm: float
    damping_loss_nmm: float
    spring_residual_nmm: float
    work_residual_nmm: float
    command_work_nmm: float
    relative_work_nmm: float


class _Lab:
    """Change frames at the three calls made by Drive, with no extra grid commits.

    Sweep.step sees the moving-frame target and inertial force for the *free*
    increment. A trial reaction changes that increment by -compliance * Fz.
    Map each trial back to the exact six-joint lab plant before testing the
    residual. This includes the change in PD error and handles torque limits.
    The frame force must never be applied a second time to the lab joints.
    """

    def __init__(self, robot):
        self.robot = robot
        self.arm = robot.arm

    @property
    def joint_limited(self):
        return self.robot.joint_limited

    @property
    def position(self):
        p = self.robot.position
        p[2] -= self.b
        return p

    def predict(self, b, db_free, speed, compliance, dt, response):
        self.b = b
        self.db_free = db_free
        self.prev_speed = speed
        self.compliance = compliance
        mass = 0.001 * inertia_kg(self.arm)
        self.external = frame_force(mass, 2 * mass / response, speed, db_free, dt)

    def prepare(self, target, dt, response):
        self.lab_goal = target.copy()
        self.lab_goal[2] += self.b + self.db_free
        self.v0 = self.robot.prepare(self.lab_goal, dt, response)
        self.inertia = self.robot.inertia
        v = self.v0.copy()
        v[2] -= self.prev_speed
        return v

    def _lab(self, dx, force):
        applied = force - self.external
        lab = dx.copy()
        lab[2] += self.db_free - self.compliance * applied[2]
        return lab, applied

    def residual(self, dx, force):
        return self.robot.residual(*self._lab(dx, force))

    def advance(self, dx, force):
        self.dp, self.contact = self._lab(dx, force)
        self.lab_tip = self.robot.advance(self.dp, self.contact)
        self.b += self.db_free - self.compliance * self.contact[2]
        result = self.lab_tip.copy()
        result[2] -= self.b
        return result


class Coupled:
    """Attach to one new Sweep. None for support means no force-induced motion."""

    def __init__(self, world: Sweep, breath: Breath, support: Support | None):
        if world.grid.index or isinstance(world.drive.robot, _Lab):
            raise ValueError("Start from a fresh stock")
        if support is not None and (support.x or support.v):
            raise ValueError("Register with unloaded support")
        self.world = world
        self.breath = breath
        self.support = support
        self.b = 0.0
        self.lab_target = world.drive.target.copy()
        self.speed = -breath.displacement(-world.dt) / world.dt
        self.robot = _Lab(world.drive.robot)
        self.robot.b = 0.0
        world.drive.robot = self.robot
        self.retries = 0

    def intervals(self, action, dt=None):
        """Split only an uncommitted contact failure. Do not advance the breath twice."""
        dt = self.world.dt if dt is None else dt
        try:
            step = self.step(action, dt)
        except BalanceFailure:
            if dt <= 0.000125:
                raise
            self.retries += 1
            for _ in range(2):
                yield from self.intervals(action, dt / 2)
        else:
            yield step

    def step(self, action, dt=None):
        w = self.world
        dt = w.dt if dt is None else dt
        if not 0 < dt <= 0.004:
            raise ValueError("Invalid mechanical step")
        robot, drive, s = self.robot, w.drive, self.support
        u = self.breath.displacement(w.grid.elapsed + dt)
        if s is None:
            mob = Mobility(dt, 0.0, 0.0)
            x0 = energy = 0.0
        else:
            mob = s.preview(dt)
            x0 = s.x
            energy = s.energy_nmm()
        du = u - (self.b - x0)
        robot.predict(
            self.b,
            du + mob.free_mm,
            self.speed,
            mob.compliance,
            dt,
            drive.support.response_s,
        )
        old = (
            drive.target,
            drive.support,
            drive.rpm,
            drive.set_rpm,
            drive.stalled,
            drive.velocity,
        )
        drive.target = self.lab_target.copy()
        drive.target[2] -= self.b + robot.db_free
        try:
            tick = w.step(action, dt=dt, external_n=robot.external)
        except BalanceFailure:
            (
                drive.target,
                drive.support,
                drive.rpm,
                drive.set_rpm,
                drive.stalled,
                drive.velocity,
            ) = old
            raise
        sample = tick.sample
        f = sample.force_n
        if s is not None:
            s.accept(mob, f[2])
            loss = s.c * (s.x - x0) ** 2 / dt
            change = s.energy_nmm() - energy
            x = s.x
        else:
            x = loss = change = 0.0
        defect = change + loss + f[2] * (x - x0)
        self.speed = (u + x - self.b) / dt
        self.b = u + x
        # Correct the accepted target to the loaded frame. Store the actual
        # physical PD spring force in the lab, and account for the relative
        # work at contact separately from what moved the specimen.
        lab_goal = robot.lab_goal
        dgoal = lab_goal - self.lab_target
        self.lab_target = lab_goal
        drive.target = lab_goal.copy()
        drive.target[2] -= self.b
        sample.target_mm = drive.target.copy()
        sample.spring_n = drive.k @ (drive.target - drive.tip)
        p = robot.dp
        v = p / dt
        dz = dgoal - p
        dv = v - robot.v0
        command = float(sample.spring_n @ dgoal)
        active = float(f[2] * du)
        relative = float(-f @ p + f[2] * (du + x - x0))
        # Change of stored arm energy plus backward-Euler losses, local
        # inertia frozen at the start of each step. N mm. With joint clipping
        # and nonlinear kinematics the measured defect need not be zero.
        arm = float(sample.spring_n @ dz + v @ drive.mass @ dv + v @ drive.damping @ p)
        error = command + active - relative - arm - change - loss
        return Result(
            tick,
            robot.lab_tip,
            self.b,
            x,
            self.speed,
            active,
            loss,
            float(defect),
            error,
            command,
            relative,
        )


class Marker:
    """Causal 30 Hz optical samples of the moving bone, including deflection.

    Only acquisition up to the preceding servo tick is available. Interpolate
    at camera exposure times, then either hold or extrapolate with a backward
    difference over three frames. Register both modes to their initial readout.
    """

    rate = 30

    def __init__(self, breath, delay_s=None, predict=False):
        if delay_s is not None and not 0 <= delay_s < math.inf:
            raise ValueError("Marker delay cannot be negative")
        if predict and delay_s is None:
            raise ValueError("Cannot predict without a marker")
        self.delay = delay_s
        self.predict = predict
        self.wave = breath
        self.previous = 0.0
        self.visible = True
        self.time = 0.0
        self.samples = [0.0]
        self.bias = self._estimate(0.0) if delay_s is not None else 0.0

    def record(self, t, shift, *, visible=True):
        """A lost sample has no value. The caller chooses when visibility is lost."""
        if not self.time < t < math.inf or not math.isfinite(shift):
            raise ValueError("Marker observations must advance")
        if self.delay is not None:
            while len(self.samples) / self.rate <= t + 1.0e-10:
                fraction = min(
                    1.0, (len(self.samples) / self.rate - self.time) / (t - self.time)
                )
                ok = visible and (self.visible or fraction >= 1.0 - 1.0e-10)
                self.samples.append(
                    self.previous + fraction * (shift - self.previous) if ok else None
                )
        self.visible = visible
        self.previous, self.time = shift, t

    def _get(self, frame):
        if frame < 0:
            # The marker was already recording before the arm started.
            return self.wave.displacement(frame / self.rate)
        return self.samples[frame]

    def _estimate(self, t):
        frame = math.floor((t - self.delay) * self.rate + 1.0e-9)
        x = self._get(frame)
        if x is None:
            return None
        if self.predict:
            prev = self._get(frame - 3)
            if prev is None:
                return None
            x += (x - prev) * (t - frame / self.rate) / 0.1
        return x

    def read(self, t):
        if self.delay is None:
            return 0.0
        if not 0 <= t <= self.time + 1.0e-9:
            raise ValueError("No future marker samples")
        value = self._estimate(t)
        return None if value is None else value - self.bias
