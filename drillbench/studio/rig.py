"""Configurable L4 laboratory fixture, expressed in mm and degrees.

This is a synthetic mechanism experiment. Neither controller runs on hardware.
Model edits always produce a new executed trajectory in fixture coordinates.
"""

from __future__ import annotations

import ctypes as ct
from copy import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
import math

import mujoco as mj
import numpy as np
import trimesh

from ..atlas.env import HOME, MAX_STEPS
from ..layers.physics import kernel, library
from ..spine.arm import BASE, ROT, DT, Arm, build_model
from ..spine.anatomy import LO, HI, STEP, SHAPE, VOL, Stock
from ..transfer.scene import part
from .coupled import Coupled, Layers, shaft_radius, template

ENGINE = "atlas-l4-rig/1"
TASK = "l4-fixture/1"
FORMAT = "drillbench.project/2"
PROGRAMS = {
    "rig_goal": "목표 보존 절삭",
    "rig_access": "절삭 후 탐침",
    "rig_bound": "오차 범위 감시 · 후퇴",
    "rig_envelope": "위치 오차 범위 · 감속",
    "rig_guard": "하중 감시 · 후퇴",
    "rig_partial": "부분 절삭 후 탐침",
    "rig_intact": "무절삭 대조군",
    "rig_heat": "절삭 · 열 탐침 · 세척",
}
# Lower, upper, slider step, display unit. Bounds define the test fixture only.
LIMITS = {
    "base_x": (-250, 250, 5, "mm"),
    "base_y": (-400, 230, 5, "mm"),
    "base_z": (-180, 180, 5, "mm"),
    "yaw": (-60, 60, 1, "°"),
    "tcp": (200, 255, 1, "mm"),
    "diameter": (2.2, 4.2, 0.1, "mm"),
    "probe": (0.8, 2.1, 0.02, "mm"),
    "tilt_x": (-8, 8, 0.5, "°"),
    "tilt_y": (-8, 8, 0.5, "°"),
    "offset_x": (-1.5, 1.5, 0.1, "mm"),
    "offset_y": (-1.5, 1.5, 0.1, "mm"),
    "feed": (2, 7, 0.1, "mm/s"),
    "margin": (-1, 2, 0.05, "mm"),
    "probe_depth": (-2, 1.5, 0.1, "mm"),
    "bias": (-2, 2, 0.1, "mm"),
    "uncertainty": (0, 2, 0.1, "mm"),
    "flow": (0.5, 1.8, 0.05, "×"),
    "load_limit": (0.1, 8, 0.1, "N"),
    "resistance": (0.6, 1.6, 0.05, "×"),
    "stiffness": (0.65, 1.35, 0.05, "×"),
}
BOUNDS = (np.array([-9.6, -11.55, 17.0]), np.array([-2.36, -4.5, 39.0]))


@dataclass(frozen=True, slots=True)
class Rig:
    base_x: float = 0.0
    base_y: float = 0.0
    base_z: float = 0.0
    yaw: float = 0.0
    tcp: float = 215.0
    shape: str = "ball"
    diameter: float = 3.3
    probe: float = 1.46
    tilt_x: float = 0.0
    tilt_y: float = 0.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    feed: float = 4.0
    margin: float = 0.0
    probe_depth: float = 0.1
    bias: float = 0.0
    uncertainty: float = 0.5
    flow: float = 1.0
    load_limit: float = 1.0
    resistance: float = 1.0
    stiffness: float = 1.0

    def __post_init__(self):
        if type(self.shape) is not str or self.shape not in ("ball", "oval"):
            raise ValueError("shape")
        for name, (low, high, *_) in LIMITS.items():
            v = getattr(self, name)
            if type(v) not in (int, float) or not low <= v <= high:
                raise ValueError(name)
            # Canonical JSON independent of integer inputs or signed zeros.
            object.__setattr__(self, name, float(v) if v else 0.0)

    def data(self):
        return asdict(self)

    @classmethod
    def from_json(cls, obj):
        if not isinstance(obj, dict) or obj.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("Invalid rig keys")
        return cls(**obj)

    @property
    def base(self):
        return BASE + [self.base_x, self.base_y, self.base_z]

    @property
    def reach(self):
        return self.tcp - 178.0

    def radius(self, tool):
        return {"drill": self.diameter / 2, "probe": self.probe / 2, "blade": 0.45}[
            tool
        ]

    def aspect(self, tool):
        return 1.3 if tool == "drill" and self.shape == "oval" else 1.0

    def frame(self, bottom):
        # The line passes through the chosen intercept on the bottom reference
        # plane. Positive X tilt moves the head towards +X on insertion.
        axis = np.r_[-np.tan(np.deg2rad([self.tilt_x, self.tilt_y])), 1.0]
        axis /= np.linalg.norm(axis)
        x = np.array([1.0, 0.0, 0.0]) - axis * axis[0]
        x /= np.linalg.norm(x)
        frame = np.column_stack((x, np.cross(axis, x), axis))
        pivot = HOME + [self.offset_x, self.offset_y, bottom - HOME[2]]
        start = pivot + axis * ((HOME[2] - bottom) / axis[2])
        return start, frame


@lru_cache(maxsize=5)
def model(tcp, yaw):
    return build_model(tcp * 0.001, yaw)


def arm_for(lab, rig, start, orientation):
    m = lab.robot if (rig.tcp, rig.yaw) == (215, 0) else model(rig.tcp, rig.yaw)
    return Arm(m, start, orientation=orientation, base=rig.base)


@lru_cache(maxsize=1)
def collision_kernel():
    fn = library().rig_blocked
    fn.argtypes = (
        [ct.c_void_p]
        + [ct.c_int] * 3
        + [ct.c_void_p, ct.c_double]
        + [ct.c_void_p] * 2
        + [ct.c_double] * 4
        + [ct.c_int]
    )
    fn.restype = ct.c_int
    return fn


@lru_cache(maxsize=12)
def fixed_grid(b):
    # 1 mm centres of neighbours and L4 outside the mutable work volume.
    start = np.array([-25, -27, 12])
    sl = tuple(map(slice, b.center + start, b.center + [15, 14, 99]))
    labels = b.labels[sl]
    mask = np.ascontiguousarray(labels > 0, dtype="f")
    sub = tuple(map(slice, LO - start, HI - start + 1))
    mask[sub][labels[sub] == 23] = 0
    return mask, start.astype(float)


GRID_ORIGIN = LO.astype(float)


def intersects(b, field, pos, axis, rig, tool, spin=False, margin=0.0):
    if field.ndim != 3 or field.dtype != np.float32 or not field.flags.c_contiguous:
        raise ValueError("Non-contiguous stock")
    fn = collision_kernel()
    fixed, origin = fixed_grid(b)
    p = np.ascontiguousarray(pos, dtype=float)
    a = np.ascontiguousarray(axis, dtype=float)
    if (
        p.shape != (3,)
        or a.shape != (3,)
        or not np.all(np.abs(p) < 1e6)
        or not abs(a @ a - 1) < 1e-6
        or not 0 <= margin <= 10
    ):
        raise ValueError("Tool frame")
    radius = rig.radius(tool)
    shaft = shaft_radius(radius) + margin
    r = 1.19 if tool == "blade" else radius
    h = r * rig.aspect(tool)
    r += margin
    h += margin
    return bool(
        fn(
            fixed.ctypes.data,
            *fixed.shape,
            origin.ctypes.data,
            1.0,
            p.ctypes.data,
            a.ctypes.data,
            r + 0.5,
            h + 0.5,
            shaft + 0.5,
            rig.reach,
            0,
        )
        or fn(
            field.ctypes.data,
            *field.shape,
            GRID_ORIGIN.ctypes.data,
            STEP,
            p.ctypes.data,
            a.ctypes.data,
            r,
            h,
            shaft,
            rig.reach,
            int(spin),
        )
    )


def inspect_rig(lab, code, rig):
    """Evaluate nominal IK, joint stop margin and arm self-contact before a run."""
    b = lab.get(code).b
    start, frame = rig.frame(b.bottom)
    direction = frame[:, 2]
    end = start - direction * ((39.0 - max(17.0, b.bottom - 3.0)) / direction[2])
    result = dict(
        status="blocked",
        reason="workspace",
        start=start.tolist(),
        end=end.tolist(),
        axis=direction.tolist(),
        base=rig.base.tolist(),
        limit=b.limit,
        bottom=b.bottom,
        goal=int(b.goal.sum()),
        pose=None,
    )
    if any(
        np.any(p < BOUNDS[0] - 1e-6) or np.any(p > BOUNDS[1] + 1e-6)
        for p in (start, end)
    ):
        return result
    try:
        arm = arm_for(lab, rig, start, frame @ ROT)
        result.update(pose=arm.transforms(), joints=np.rad2deg(arm.ref).tolist())
        clearance = math.inf
        error = 0.0
        for target in np.linspace(start, end, 17):
            arm.data.qpos[:] = arm.setpoint(target, 12)
            mj.mj_forward(arm.m, arm.data)
            if arm.data.ncon:
                return dict(result, reason="self_contact")
            margin = np.minimum(
                arm.m.jnt_range[:, 1] - arm.data.qpos,
                arm.data.qpos - arm.m.jnt_range[:, 0],
            )
            clearance = min(clearance, float(np.rad2deg(margin.min())))
            error = max(error, float(np.linalg.norm(arm.tip - target)))
            if (
                np.linalg.norm(arm.data.xmat[arm.tool].reshape(3, 3) - frame @ ROT)
                > 1.0e-4
            ):
                return dict(result, reason="orientation")
        result.update(ik_error=error, joint_margin=clearance)
        if clearance < 0.5 or error > 0.01:
            return dict(result, reason="range")
    except (ValueError, np.linalg.LinAlgError):
        return dict(result, reason="unreachable")
    if intersects(b, b.initial, start, direction, rig, "drill", False, 0.0):
        return dict(result, reason="occupied")
    return dict(result, status="ok", reason=None)


class RigLayers(Layers):
    def __init__(self, b, rig, axis):
        self.rig = rig
        self.axis = np.ascontiguousarray(axis, dtype=float)
        self.aspect = 1.0
        self.oriented = kernel(oriented=True)
        super().__init__(b)

    def _template(self, b):
        original = template(b)
        if self.rig.stiffness == 1:
            return original
        p = copy(original)
        p.spring = p.spring.copy()
        p.props = p.props.copy()
        p.spring[:, 1] *= self.rig.stiffness
        p.props[:, 0] *= self.rig.stiffness
        p.props[:, 2] *= self.rig.stiffness
        return p

    def _near(self, state, tip, r):
        d = self.w.q - tip
        projection = np.clip(d @ self.axis, 0.0, self.rig.reach)
        d -= projection[:, None] * self.axis
        return np.any(np.einsum("ij,ij->i", d, d) < (r * self.aspect + 0.36) ** 2)

    def step(self, state, r, move):
        self.axis = state.measured_axis()
        self.aspect = self.rig.aspect(state.tool)
        super().step(state, r, move)

    def _integrate(self, tip, r, shaft):
        w = self.w
        w.last.fill(0.0)
        status = self.oriented(
            len(w.q),
            len(w.active),
            0.004,
            r,
            0.0,
            0.0,
            *w.pointers,
            tip.ctypes.data,
            w.last.ctypes.data,
            shaft,
            self.axis.ctypes.data,
            self.aspect,
            self.rig.reach,
        )
        if status:
            raise RuntimeError("Tissue integration outside fixture")


class CutterStock(Stock):
    """One density field for rendering, tool clearance, wear, and material removal."""

    def __init__(self, b, rig, arm):
        super().__init__(b)
        self.rig = rig
        self.arm = arm

    def contact(self, pos, speed, hardness, dt):
        radius = self.rig.diameter * 0.5
        aspect = self.rig.aspect("drill")
        span = radius * aspect
        lo = np.maximum(np.floor((pos - span - LO) / STEP).astype(int), 0)
        hi = np.minimum(np.ceil((pos + span - LO) / STEP).astype(int) + 1, SHAPE)
        sl = tuple(map(slice, lo, hi))
        inside = self.field[sl] >= 0.5
        if not inside.any():
            return np.zeros(3)
        delta = pos - self.xyz[sl]
        radial2 = np.einsum("...i,...i->...", delta, delta)
        if aspect != 1.0:
            axis = self.arm.data.xmat[self.arm.tool].reshape(3, 3)[:, 2]
            z = delta @ axis
            radial2 += (1 / (aspect * aspect) - 1) * z * z
        overlap = inside & (radial2 < radius**2)
        if not overlap.any():
            return np.zeros(3)
        r = np.sqrt(np.maximum(radial2[overlap], 0))
        normal = delta[overlap]
        depth = 1 - r / radius
        if aspect != 1.0:
            normal += (1 / (aspect * aspect) - 1) * z[overlap, None] * axis
            r = np.linalg.norm(normal, axis=1)
        force = (normal.T @ (depth / np.maximum(r, 1.0e-6))) * VOL * 2.6 * hardness
        if speed > 0.05:
            self.wear[sl][overlap] += (depth + 0.04) * (dt * 56 * speed / hardness)
            gone = overlap & (self.wear[sl] >= 1.0)
            if gone.any():
                ix = tuple(k + offset for k, offset in zip(np.nonzero(gone), lo))
                self.removed.extend(np.ravel_multi_index(ix, SHAPE).tolist())
                self.hit += int(self.anatomy.goal[ix].sum())
                self.spill += int((~self.anatomy.allowed[ix]).sum())
                self.field[ix] = 0.0
        return force


@lru_cache(maxsize=64)
def instruments(tool, r, aspect, length):
    ball = (
        trimesh.creation.box([0.42, 1.7, 1.6])
        if tool == "blade"
        else trimesh.creation.icosphere(3, r)
    )
    ball.apply_scale([1.0, 1.0, aspect])
    shaft = trimesh.creation.cylinder(shaft_radius(r), length, sections=36)
    shaft.apply_translation([0.0, 0.0, -length / 2])
    return [part(m.vertices, m.faces, k) for m, k in ((ball, 91), (shaft, 92))]


class RigWorld(Coupled):
    def __init__(self, lab, case, rig, render=False):
        self.rig = rig
        info = inspect_rig(lab, case, rig)
        if info["status"] != "ok":
            raise ValueError("Rig: " + info["reason"])
        self.start, self.frame = rig.frame(info["bottom"])
        self.axis = self.frame[:, 2].copy()
        self.alarm = None
        self.first_spill = None
        self.first_block = None
        self.max_track = 0.0
        self.peak_effort = 0.0
        self.limit_ticks = 0
        self.peak_torque = np.zeros(6)
        self.min_joint_gap = 360.0
        self.at_bound = False
        super().__init__(
            lab, case, render, start=self.start, orientation=self.frame @ ROT
        )

    def _make_network(self):
        n = super()._make_network()
        n.flow_scale = self.rig.flow
        return n

    def _make_arm(self, start, orientation):
        return arm_for(self.lab, self.rig, start, orientation)

    def _make_stock(self):
        return CutterStock(self.bone, self.rig, self.arm)

    def _make_tissue(self):
        self.lags = []
        return RigLayers(self.bone, self.rig, self.axis)

    def _radius(self):
        return self.rig.radius(self.tool)

    def _resistance(self, ix):
        return super()._resistance(ix) * self.rig.resistance

    def measured_axis(self):
        return -self.arm.data.xmat[self.arm.tool].reshape(3, 3)[:, 2]

    def _next_target(self, v):
        if v[2]:
            speed = -self.rig.feed if v[2] == -4 else float(v[2])
            # Stop at the limiting plane, staying on the requested line.
            travel = speed * DT
            dz = (
                np.clip(self.target[2] + travel * self.axis[2], 17.0, 39.0)
                - self.target[2]
            )
            target = self.target + self.axis * (dz / self.axis[2])
            self.at_bound = v[2] < 0 and abs(dz) < 1e-9
        elif v[0] or v[1]:
            target = self.target + v * DT
        else:
            return self.target
        if np.any(target < BOUNDS[0] - 1e-7) or np.any(target > BOUNDS[1] + 1e-7):
            self.at_bound = True
            return self.target
        return target

    def _blocked(self, target, r, move, spin, v):
        if self.at_bound:
            return True
        if move in ("lift", "hold", "rinse", "heat"):
            return False
        # The guard checks the commanded pose. Material updates use actual FK.
        return self.collision(target, self.tool, spin=spin, margin=0.12)

    def collision(self, target, tool, *, spin=False, margin=0.0):
        return intersects(
            self.bone, self.stock.field, target, self.axis, self.rig, tool, spin, margin
        )

    def _tissue_step(self, tip, r, move):
        super()._tissue_step(tip, r, move)
        a = self.arm
        tau = np.abs(a.data.ctrl)
        np.maximum(self.peak_torque, tau, out=self.peak_torque)
        effort = float(np.max(tau / a.m.actuator_forcerange[:, 1]))
        self.peak_effort = max(self.peak_effort, effort)
        self.limit_ticks += int(effort >= 0.999999)
        gap = float(np.rad2deg((a.m.jnt_range[:, 1] - np.abs(a.data.qpos)).min()))
        self.min_joint_gap = min(self.min_joint_gap, gap)
        self.max_track = max(self.max_track, float(np.linalg.norm(tip - self.target)))

    def tool_mesh(self):
        rot = self.arm.data.xmat[self.arm.tool].reshape(3, 3)
        meshes = instruments(
            self.tool, self._radius(), self.rig.aspect(self.tool), self.rig.reach
        )
        for v, f, n, k in meshes:
            yield part(v @ rot.T + self.arm.tip, f, k, n @ rot.T)

    def step(self, request, *, lag=0, render=True):
        self.at_bound = False
        row = super().step(request, lag=lag, render=render)
        if self.alarm is None and self.peak_force >= self.rig.load_limit:
            self.alarm = self.k
        if self.first_spill is None and self.stock.spill:
            self.first_spill = self.k
        if self.first_block is None and self.blocked:
            self.first_block = self.k
        if self.at_bound and self.status == "bone":
            self.status = "workspace"
        row.update(
            alarm=self.alarm,
            first_spill=self.first_spill,
            first_block=self.first_block,
            status=self.status,
        )
        return row

    def record(self):
        row = super().record()
        r = self._radius()
        aspect = self.rig.aspect(self.tool)
        a = self.measured_axis()
        padding = r * math.sqrt(1 + (aspect * aspect - 1) * a[2] ** 2)
        row.update(
            tool_radius=r,
            tool_aspect=aspect,
            shaft_radius=shaft_radius(r),
            clearance=float(row["z"] - self.bone.limit - padding),
            planned_gap=float(row["z"] - self.bone.limit - self.rig.bias - padding),
            alarm=self.alarm,
            first_spill=self.first_spill,
            first_block=self.first_block,
            error=float(np.linalg.norm(self.arm.tip - self.target)),
            max_error=self.max_track,
            peak_effort=self.peak_effort,
            limit_ticks=self.limit_ticks,
            joint_margin=self.min_joint_gap
            if self.tick
            else float(
                np.rad2deg(
                    (self.arm.m.jnt_range[:, 1] - np.abs(self.arm.data.qpos)).min()
                )
            ),
            fx=float(self.force[0]),
            fy=float(self.force[1]),
            fz=float(self.force[2]),
        )
        for i, (q, u, peak) in enumerate(
            zip(self.arm.data.qpos, self.arm.data.ctrl, self.peak_torque), 1
        ):
            row[f"q{i}"] = float(np.rad2deg(q))
            row[f"tau{i}"] = float(u)
            row[f"max_tau{i}"] = float(peak)
        return row

    def restore(self, saved):
        owner, pending, actions, lags = saved
        if owner is not self:
            raise ValueError("Snapshot belongs to another episode")
        self.__init__(self.lab, self.bone.meta["case"], self.rig)
        for cmd, lag in zip(actions, lags, strict=True):
            self.step(cmd, lag=lag, render=False)
        if self.pending != pending:
            raise RuntimeError("Inconsistent delay queue")


def motion_plan(w, policy):
    """Open-loop references with a fixed 10.5 second test horizon.

    If feed is too slow the experiment ends in the middle of the programme.
    Probe controls share identical timestamps and use the same motion schedule.
    """
    if policy not in PROGRAMS:
        raise ValueError("Unknown rig programme")
    rig = w.rig
    c = float(w.axis[2])
    travel = HOME[2] - w.bone.bottom - rig.bias
    step = 0.1 * rig.feed * c
    if policy in ("rig_goal", "rig_heat", "rig_bound", "rig_envelope"):
        rz = rig.radius("drill") * math.sqrt(1 + (rig.aspect("drill") ** 2 - 1) * c * c)
        dist = max(0.0, HOME[2] - w.bone.limit - rig.bias - rz - rig.margin + 0.10)
        coarse = max(0, math.floor((dist - 0.65) / step))
        fine = round((dist - step * coarse) / (0.1 * c))
        plan = ["drill"] * coarse + ["fine"] * fine
        plan += ["lift"] * (math.ceil(dist / (1.8 * c)) + 1)
        if policy == "rig_heat":
            lower = round(
                (HOME[2] - w.bone.limit - rig.bias - 2.05 + rig.probe_depth) / (0.7 * c)
            )
            plan += ["mount_probe"] + ["lower"] * lower + ["heat"] * 8 + ["rinse"] * 5
            plan += ["lift"] * (math.ceil(lower * 0.7 / 1.8) + 1)
        return (plan + ["hold"] * MAX_STEPS)[:MAX_STEPS]
    approach = max(0, round((travel - 0.45 - rig.margin) / step))
    count = {"rig_partial": approach // 2, "rig_intact": 0}.get(policy, approach)
    retract = math.ceil(approach * step / (1.8 * c)) + 1
    probe = round((travel - w.tissue.p.fit[0] + rig.probe_depth) / (0.7 * c))
    plan = (
        ["drill"] * count
        + ["hold"] * (approach - count)
        + ["lift"] * retract
        + ["mount_probe"]
        + ["lower"] * probe
        + ["hold"] * 3
    )
    return (plan + ["lift"] * MAX_STEPS)[:MAX_STEPS]


def drive(w, policy, lag=0):
    stopped = False
    for action in motion_plan(w, policy):
        # One observation per 100 ms request. Lag stays in the robot queue.
        if policy in ("rig_guard", "rig_bound") and w.alarm is not None:
            stopped = True
        if (
            policy in ("rig_bound", "rig_envelope")
            and action in ("drill", "fine")
            and not stopped
        ):
            # Use the plan, encoder, configured error bound and already queued
            # request. The scorer alone knows the true clearance and cut labels.
            c = float(w.axis[2])
            rz = w.rig.radius("drill") * math.sqrt(
                1 + (w.rig.aspect("drill") ** 2 - 1) * c * c
            )
            planned = w.bone.limit + w.rig.bias
            queued = (
                {"drill": w.rig.feed, "fine": 1.0}.get(w.pending, 0.0) * 0.1 * c * lag
            )
            budget = (
                min(w.arm.tip[2], w.target[2])
                - planned
                - rz
                - w.rig.uncertainty
                - w.rig.margin
                - queued
            )
            if policy == "rig_envelope":
                # Deliberately separate geometric guarding from the force trigger.
                # Leave an additional half fine increment in this synthetic fixture.
                budget -= 0.05 * c
            if budget < 0.1 * c - 1.0e-8:
                stopped = True
            elif action == "drill" and budget < w.rig.feed * 0.1 * c:
                action = "fine"
        if stopped:
            action = "lift" if w.arm.tip[2] < 38.95 else "hold"
        yield action
