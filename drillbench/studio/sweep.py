"""Closed-loop M1 research coupon. No clinical anatomy or physical control."""

from dataclasses import dataclass, asdict, replace
import math
from time import perf_counter
import numpy as np

from .actuation import Robot
from .cut import (
    ENGINE,
    TASK,
    SECOND,
    PHASE_INTERFACE,
    Layer,
    Mechanism,
    PARCEL,
    MARROW,
)
from .fluted import FLUTED
from .lamina import TOP, Experiment, specimen, alarm_and_limit, entry_limit
from .milling import MAX_RPM
from .servo import BalanceFailure, Drive, Support, Sample

DT = 0.002
VIEW_DT = 0.1
ENTRY_RELEASE_S = 0.1  # assumed 10 controller time constants after turning


@dataclass(frozen=True, slots=True)
class Action:
    velocity_mm_s: tuple
    rpm: float

    def __post_init__(self):
        if not (
            len(self.velocity_mm_s) == 3
            and math.hypot(*self.velocity_mm_s) <= 7.0 + 1.0e-9
            and 0 <= self.rpm <= MAX_RPM
        ):
            raise ValueError("Invalid velocity or spindle command")


@dataclass(slots=True)
class Tick:
    sample: Sample
    factor: float
    action: Action
    removed_by_layer: np.ndarray
    joint_limited: bool
    fracture: bool
    alarm_n: float


@dataclass(slots=True)
class Frame:
    tick: int
    field: np.ndarray
    pose: np.ndarray
    joints: np.ndarray


class Sweep:
    """World state at the 500 Hz mechanical boundary. Policy sees observe() only."""

    def __init__(self, case=Experiment(), *, h=1 / 3, dt=DT, start=None):
        if not isinstance(case, Experiment) or dt not in (0.001, 0.002, 0.004, 0.0005):
            raise ValueError("Unsupported milling experiment")
        self.case, self.dt = case, dt
        self.grid = g = specimen(case, h)
        law = case.fluted_law or FLUTED
        self.lateral = alarm_and_limit(case.layer_mm, law)
        self.axial = entry_limit(law)
        self.entry_until = -math.inf
        self.alarm, self.hold = self.axial
        if start is None:
            start = TOP + np.array([0.0, -case.width / 2, g.mill.radius])
        robot = Robot(start, location=start)
        self.drive = Drive(
            g,
            start,
            robot=robot,
            axis=(0.0, 0.0, -1.0),
            support=Support(alarm_n=self.alarm),
        )
        self.last = None
        self.through = None
        self.columns = g.solid.any(axis=2)

    def observe(self):
        drive = self.drive
        s = drive.last
        return dict(
            time_s=self.grid.elapsed,
            tip_mm=drive.tip.tolist(),
            target_mm=drive.target.tolist(),
            tool=self.grid.mill.observe(),
            rpm=drive.rpm,
            force_n=s.force_n.tolist() if s else [0.0] * 3,
            alarm=bool(s and s.alarm),
            alarm_n=self.alarm,
            torque_nm=s.cut.torque_nm if s else 0.0,
            stalled=drive.stalled,
        )

    def frame(self):
        arm = self.drive.robot.arm
        return Frame(
            self.grid.index,
            self.grid.field.copy(),
            np.array(arm.transforms()),
            arm.data.qpos.copy(),
        )

    def _govern(self, velocity):
        s = self.drive.last
        if s is None or s.force_n @ velocity > 0:
            return 1.0
        if s.stalled or self.drive.robot.joint_limited:
            return 0.0
        load = (self.hold - s.load_n) / (self.hold - self.alarm)
        headroom = 1.0 / max(1.0, s.utilization)
        return max(0.0, min(load, headroom))

    def intervals(self, action, dt=None):
        """Retry only uncommitted balance failures. Keep every accepted substep."""
        dt = self.dt if dt is None else dt
        try:
            result = self.step(action, dt=dt)
        except BalanceFailure:
            if dt <= 0.000125:
                raise
            for _ in range(2):
                yield from self.intervals(action, dt / 2.0)
        else:
            yield result

    def step(self, action, *, external_n=(0.0, 0.0, 0.0), dt=None):
        dt = self.dt if dt is None else dt
        if not isinstance(action, Action):
            raise ValueError("Expected an M1 action")
        g, d = self.grid, self.drive
        v = np.array(action.velocity_mm_s)
        factor = self._govern(v)
        target = d.target + dt * factor * v
        if np.max(abs(target - TOP)) > 12.0:
            raise ValueError("Outside the offline work envelope")
        current = g.layer_mm3.copy()
        before = len(g.breaks)
        arm = d.robot.arm
        d.axis = arm.data.xmat[arm.tool].reshape(3, 3)[:, 2].copy()
        # The governor reads the last sample with its own threshold.
        # Assign the next threshold from commanded motion, never measured load.
        # A horizontal sweep with a tiny downward component stays lateral.
        downward = -v[2] > math.hypot(v[0], v[1])
        axial = downward or g.elapsed < self.entry_until - 1e-9
        alarm, hold = self.axial if axial else self.lateral
        if d.support.alarm_n != alarm:
            d.support = replace(d.support, alarm_n=alarm)
        s = d.step(target, dt, rpm=action.rpm, external_n=external_n)
        self.alarm, self.hold = alarm, hold
        if downward:
            self.entry_until = g.elapsed + ENTRY_RELEASE_S
        if (
            self.through is None
            and s.cut.removed_mm3
            and s.tip_mm[2] - g.mill.radius < TOP[2] - self.case.lamina.thickness + 1.0
        ):
            residual = np.sum(g.solid * (1 - g.wear), axis=2) * g.h
            holes = np.argwhere(self.columns & (residual < 1.0e-8))
            if len(holes):
                q = [float(axis[j]) for j, axis in zip(holes[0], g.axes)]
                self.through = dict(
                    time_s=g.elapsed,
                    xy_mm=q,
                    tip_mm=s.tip_mm.tolist(),
                    target_mm=target.tolist(),
                    jump_mm=0.0,
                    jump_s=g.elapsed,
                    axial_jump_mm=0.0,
                    displacement_mm=[0.0] * 3,
                )
        if self.through is not None:
            through = self.through
            if g.elapsed - through["time_s"] <= 0.100000001:
                x = (s.tip_mm - through["tip_mm"]) - (
                    s.target_mm - through["target_mm"]
                )
                direction = np.asarray(through["target_mm"]) - through["tip_mm"]
                extra = float(direction @ x) / max(1.0e-10, math.hypot(*direction))
                if extra > through["jump_mm"]:
                    through.update(
                        jump_mm=extra, jump_s=g.elapsed, displacement_mm=x.tolist()
                    )
                through["axial_jump_mm"] = max(through["axial_jump_mm"], float(-x[2]))
        self.last = Tick(
            s,
            factor,
            action,
            g.layer_mm3 - current,
            d.robot.joint_limited,
            len(g.breaks) > before,
            alarm,
        )
        return self.last


SAMPLES = np.dtype(
    [
        ("time_s", "<f8"),
        ("dt_s", "<f8"),
        ("pass_no", "<i2"),
        ("phase", "U10"),
        ("requested_mm_s", "<f8", (3,)),
        ("set_rpm", "<f8"),
        ("factor", "<f8"),
        ("target_mm", "<f8", (3,)),
        ("tip_mm", "<f8", (3,)),
        ("velocity_mm_s", "<f8", (3,)),
        ("feed_mm_s", "<f8"),
        ("axis", "<f8", (3,)),
        ("rpm", "<f8"),
        ("next_rpm", "<f8"),
        ("chip_um", "<f8"),
        ("local_bite_um", "<f8"),
        ("force_n", "<f8", (3,)),
        ("load_n", "<f8"),
        ("normal_n", "<f8"),
        ("tangential_n", "<f8"),
        ("moment_nm", "<f8", (3,)),
        ("torque_nm", "<f8"),
        ("demand_nm", "<f8"),
        ("power_w", "<f8"),
        ("utilization", "<f8"),
        ("feed_j", "<f8"),
        ("drive_j", "<f8"),
        ("heat_j", "<f8"),
        ("fracture_j", "<f8"),
        ("kinetic_j", "<f8"),
        ("drag_heat_j", "<f8"),
        ("stored_j", "<f8"),
        ("overlap_mm", "<f8"),
        ("removed_mm3", "<f8"),
        ("layer_mm3", "<f8", (len(Layer),)),
        ("parcel_end", "<i8"),
        ("marrow_end", "<i8"),
        ("alarm", "?"),
        ("alarm_n", "<f8"),
        ("stalled", "?"),
        ("joint_limited", "?"),
        ("fracture", "?"),
        ("through", "?"),
        ("force_residual_n", "<f8"),
        ("pore_end", "<i8"),
    ]
)


@dataclass(slots=True)
class Trial:
    world: Sweep
    samples: np.ndarray
    parcels: np.ndarray
    marrow: np.ndarray
    pore: np.ndarray
    frames: list
    summary: dict


class Recorder:
    def __init__(self, world, capture):
        self.world = world
        self.records = []
        self.parcels = []
        self.marrow = []
        self.pore = []
        self.a = self.b = self.c = 0
        self.frames = [world.frame()] if capture else []
        self.next_frame = VIEW_DT

    def add(self, tick, phase, turn):
        s = tick.sample
        e = s.cut
        if len(e.parcels):
            self.parcels.append(e.parcels)
            self.a += len(e.parcels)
        if len(e.marrow):
            self.marrow.append(e.marrow)
            self.b += len(e.marrow)
        if len(s.pore_release):
            self.pore.append(s.pore_release)
            self.c += len(s.pore_release)
        self.records.append(
            (
                e.time_s,
                e.dt_s,
                turn,
                phase,
                tick.action.velocity_mm_s,
                tick.action.rpm,
                tick.factor,
                s.target_mm,
                s.tip_mm,
                e.velocity_mm_s,
                math.hypot(*e.velocity_mm_s),
                e.axis,
                e.rpm,
                s.next_rpm,
                e.chip_um,
                s.max_local_bite_um,
                s.force_n,
                s.load_n,
                e.normal_n,
                e.tangential_n,
                e.moment_nm,
                e.torque_nm,
                s.demand_nm,
                e.drive_j / e.dt_s,
                s.utilization,
                e.feed_j,
                e.drive_j,
                e.heat_j,
                e.fracture_j,
                e.kinetic_j,
                s.drag_heat_j,
                s.stored_j,
                s.overlap_mm,
                e.removed_mm3,
                tick.removed_by_layer,
                self.a,
                self.b,
                s.alarm,
                tick.alarm_n,
                s.stalled,
                tick.joint_limited,
                tick.fracture,
                self.world.through is not None,
                s.balance_n,
                self.c,
            )
        )
        if self.frames and e.time_s >= self.next_frame - 1.0e-9:
            self.frames.append(self.world.frame())
            self.next_frame += VIEW_DT

    def finish(self, complete, start):
        w = self.world
        g = w.grid
        if self.frames and self.frames[-1].tick != g.index:
            self.frames.append(w.frame())
        s = np.array(self.records, dtype=SAMPLES)
        parcels = (
            np.concatenate(self.parcels) if self.parcels else np.empty(0, dtype=PARCEL)
        )
        marrow = (
            np.concatenate(self.marrow) if self.marrow else np.empty(0, dtype=MARROW)
        )
        pores = np.concatenate(self.pore) if self.pore else np.empty(0, dtype=MARROW)
        active = s["removed_mm3"] > 0
        slowdown = (s["factor"] < 1.0) & (
            np.linalg.norm(s["requested_mm_s"], axis=1) > 0.0
        )
        outside = set()
        for i in np.flatnonzero(active):
            outside.update(
                g.mill.outside(
                    s["rpm"][i],
                    s["feed_mm_s"][i],
                    s["local_bite_um"][i],
                    angle=90.0,
                    depth=w.case.layer_mm,
                )
            )

        def duration(mask):
            return float(s["dt_s"][mask].sum())

        engine, task = SECOND if w.case.version == 2 else (ENGINE, TASK)
        summary = dict(
            engine=engine,
            task=task,
            emissions=PHASE_INTERFACE,
            specimen=asdict(w.case.lamina),
            tool=g.mill.observe(),
            model=g.mill.law,
            extrapolations=sorted(outside),
            dt_s=w.dt,
            pitch_mm=g.h,
            steps=g.index,
            path_complete=bool(complete),
            complete=bool(complete and w.through is not None),
            passes=int(s["pass_no"].max()),
            layer_mm=w.case.layer_mm,
            speed_mm_s=w.case.feed,
            width_mm=w.case.width,
            command_rpm=w.case.rpm,
            peak_force_n=float(s["load_n"].max()),
            peak_torque_nm=g.peak_torque_nm,
            peak_power_w=g.peak_w,
            peak_chip_um=float(s["chip_um"].max()),
            peak_local_bite_um=float(s["local_bite_um"].max()),
            max_overlap_mm=float(s["overlap_mm"].max()),
            force_balance_n=float(s["force_residual_n"].max()),
            cuts=int(active.sum()),
            removed_mm3=g.total_mm3,
            mineral_mm3=g.mineral_mm3,
            marrow_mm3=g.marrow_mm3,
            layers_mm3={k.name.lower(): float(g.layer_mm3[k]) for k in Layer},
            modes_mm3={k.name.lower(): float(g.mode_mm3[k]) for k in Mechanism},
            parcels=len(parcels),
            drive_j=g.drive_j,
            feed_j=g.feed_j,
            fracture_j=g.fracture_j,
            kinetic_j=g.kinetic_j,
            heat_j=g.heat_j,
            drag_heat_j=float(s["drag_heat_j"].sum()),
            pore_mm3=w.drive.compacted_mm3,
            volume_error_mm3=abs(g.total_mm3 - g.mineral_mm3 - g.marrow_mm3),
            work_error_j=abs(g.residual_j),
            wear_error_mm3=abs(
                g.total_mm3 + w.drive.compacted_mm3 - float(g.wear.sum()) * g.h**3
            ),
            alarm_n=w.lateral[0],
            hold_n=w.lateral[1],
            entry_alarm_n=w.axial[0],
            entry_hold_n=w.axial[1],
            entry_release_s=ENTRY_RELEASE_S,
            alarm_s=duration(s["alarm"]),
            min_dt_s=float(s["dt_s"].min()),
            refined_steps=int((s["dt_s"] < w.dt).sum()),
            slowed_s=duration(slowdown),
            saturated_s=duration(s["utilization"] > 1.0),
            stall_s=duration(s["stalled"]),
            command_off_s=duration(s["set_rpm"] == 0),
            held_s=duration(slowdown & (s["factor"] == 0.0)),
            joint_limited_s=duration(s["joint_limited"]),
            first_break=g.breaks[0] if g.breaks else None,
            through=w.through,
            through_s=w.through["time_s"] if w.through else None,
            jump_mm=w.through["jump_mm"] if w.through else None,
            elapsed_s=g.elapsed,
        )
        summary["wall_s"] = perf_counter() - start
        summary["wall_per_sim_s"] = summary["wall_s"] / g.elapsed
        return Trial(w, s, parcels, marrow, pores, self.frames, summary)


def path(case):
    for i in range(1, case.passes + 1):
        yield i, "layer", 2, -case.layer_mm, min(1.0, case.feed)
        if case.width:
            yield i, "sweep", 1, case.width * (1 if i % 2 else -1), case.feed


def simulate(case=Experiment(), *, h=1 / 3, dt=DT, capture=True, consume=None):
    """Run one physical experiment with optional synchronous /2 emission sink."""
    return run_path(case, path(case), h=h, dt=dt, capture=capture, consume=consume)


class Script:
    """One command per tick, chosen from the state the previous tick reached."""

    def __init__(self, segments, after_stop=()):
        self.segments, self.after_stop = segments, after_stop
        self.complete = True

    def __call__(self, world):
        rpm, dt = world.case.rpm, world.dt
        for i, phase, k, displacement, rate in self.segments:
            goal = world.drive.target[k] + displacement
            budget = math.ceil((3.0 * abs(displacement) / rate + 1.0) / dt)
            for _ in range(budget):
                remaining = goal - world.drive.target[k]
                if abs(remaining) < 1.0e-9:
                    break
                v = np.zeros(3)
                v[k] = np.clip(remaining / dt, -rate, rate)
                yield Action(tuple(v), rpm), phase, i
            else:
                self.complete = False
                break
        for _ in range(round(0.16 / dt)):
            yield Action((0.0, 0.0, 0.0), rpm), "dwell", i
        for _ in range(round(0.14 / dt)):
            yield Action((0.0, 0.0, 0.0), 0.0), "stop", i
        for phase, action in self.after_stop:
            yield action, phase, i


def run_path(case, segments, *, h, dt, capture, consume, after_stop=()):
    """Share the M1 controller and recorder with tasks owning a distinct route."""
    start = perf_counter()
    world = Sweep(case, h=h, dt=dt)
    log = Recorder(world, capture)
    script = Script(segments, after_stop)
    for action, phase, i in script(world):
        for row in world.intervals(action):
            if consume is not None:
                consume(world, row)
            log.add(row, phase, i)
    return log.finish(script.complete, start)


def archive(trial, *, summary=None, fluid=None):
    """All accepted physical samples, offsets and replay snapshots. No pickle."""
    import io
    import json

    g = trial.world.grid
    fields = dict(
        summary=np.array(
            json.dumps(trial.summary if summary is None else summary, allow_nan=False)
        ),
        settings=np.array(json.dumps(asdict(trial.world.case), allow_nan=False)),
        samples=trial.samples,
        parcels=trial.parcels,
        marrow=trial.marrow,
        pore=trial.pore,
        x_mm=g.axes[0],
        y_mm=g.axes[1],
        z_mm=g.axes[2],
        layer=g.layers,
        frame_tick=np.array([f.tick for f in trial.frames], dtype="<i8"),
        frame_field=np.asarray([f.field for f in trial.frames]),
        frame_pose=np.asarray([f.pose for f in trial.frames]),
        frame_joints=np.asarray([f.joints for f in trial.frames]),
    )
    if fluid is not None:
        fields["fluid"] = fluid
    handle = io.BytesIO()
    np.savez_compressed(handle, **fields)
    return handle.getvalue()
