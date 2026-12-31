"""CPU milling fixtures in a fixed laboratory. Positions in millimetres.

The inner centre is a common anatomical target, not a new CT search for
each method. The controller knows the planned mount only. Offset is applied
to the stock, not to the robot pose or its readout.
"""

from dataclasses import dataclass, replace
import math

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from drillbench.spine.arm import ROT
from drillbench.studio.actuation import Robot
from drillbench.studio.fluted import SPACED
from drillbench.studio.lamina import (
    TOP,
    RADIUS,
    Experiment,
    alarm_and_limit,
    entry_limit,
)
from drillbench.studio.laminar_window import Envelope, disk
from drillbench.studio.servo import Drive, Support
from drillbench.studio.sweep import Sweep, Tick, DT, ENTRY_RELEASE_S
from drillbench.studio.wedge import specimen


@dataclass(frozen=True)
class Offset:
    shift_mm: float = 0.0
    pitch_deg: float = 0.0

    def __post_init__(self):
        if not abs(self.shift_mm) <= 1 or not abs(self.pitch_deg) <= 5:
            raise ValueError("Unsupported placement error")


class Mount:
    """Planned rotation about the centre of the lower face and actual stock pose."""

    def __init__(self, wedge, *, normal=False, error=Offset()):
        self.wedge = wedge
        self.pivot = np.array([0.0, 0.0, -wedge.thickness])
        a, b = wedge.normals
        self.axes = np.eye(3)
        if normal:
            along = np.r_[0.0, 1.0, wedge.slopes[1, 1]]
            along /= np.linalg.norm(along)
            self.axes = np.column_stack((np.cross(along, b), along, b))
        self.turn_deg = math.degrees(math.acos(min(1.0, self.axes[2, 2])))
        # Highest initial centre at the first turn, in planned tool coordinates.
        # Reserve 1.8 mm for positioning, voxel extent and fit residuals.
        local = a @ self.axes
        if local[2] <= 0.2:
            raise ValueError("Planned approach grazes the outer wall")
        self.surface = (a[2] / local[2] - 1) * wedge.thickness
        self.outer_slope = -local[:2] / local[2]
        z = self.surface - 1.5 * self.outer_slope[1] + RADIUS / local[2] + 1.8
        self.start = np.array([0.0, -1.5, z])
        self.center = self.pivot - self.axes @ self.pivot
        # Specimen turns about the initial x axis at the inner target,
        # then moves normally. A positive shift brings bone toward the burr.
        t = math.radians(error.pitch_deg)
        c, s = math.cos(t), math.sin(t)
        inv = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
        self.rotation = inv @ self.axes
        self.origin = self.pivot - self.rotation @ self.pivot - b * error.shift_mm
        self.n = wedge.normals @ self.rotation
        if np.min(self.n[:, 2]) <= 0.15:
            raise ValueError("Unresolved wedge")
        self.dist = np.array([a @ self.origin, b @ (self.origin - self.pivot)])

    def to_bone(self, q):
        return np.asarray(q) @ self.rotation.T + self.origin

    def profile(self, x, y):
        # Linear equations n.q+d=0, solved in the spindle frame.
        top, base = (
            -(n[0] * x + n[1] * y + d) / n[2] for n, d in zip(self.n, self.dist)
        )
        return top, base, *self.n[:, 2]

    def depth(self, centre):
        """Positive for the part of a sphere below the inner tangent plane."""
        return RADIUS - (np.asarray(centre) @ self.n[1] + self.dist[1])


class Curved:
    """Two CT height fields directly projected in the machine's tool frame."""

    def __init__(self, outer, inner, pitch):
        self.sheet = Envelope(outer, inner, pitch)
        x, y = np.mgrid[-60:61, -83:84] * 0.05
        hi, lo = self.sheet.at(x, y)
        valid = np.isfinite(hi) & np.isfinite(lo) & (hi > lo)
        required = np.hypot(x, np.maximum(0.0, np.abs(y) - 1.5)) <= RADIUS + 0.15
        if not valid[required].all():
            raise ValueError("Missing measured face")
        self.tree = cKDTree(np.stack([x[valid], y[valid], lo[valid]], axis=1))

    def profile(self, x, y):
        u, v = self.sheet.at(x, y)
        valid = np.isfinite(u) & np.isfinite(v) & (u > v)
        # Only the stock margins can lack a chord. Exclude that column.
        # Finite sentinels avoid propagating NaNs into neighbouring gradients.
        h = self.sheet.pitch

        def cosines(z):
            dx, dy = np.gradient(
                np.where(valid, z, 0), x[1, 0] - x[0, 0], y[0, 1] - y[0, 0]
            )
            return 1 / np.sqrt(1 + dx**2 + dy**2)

        if np.min([x.shape[0], y.shape[1]]) < 2 or h <= 0:
            raise ValueError("Need a grid of coordinates")
        return np.where(valid, u, 0.0), np.where(valid, v, 0.0), cosines(u), cosines(v)

    def depth(self, centre):
        # The gap is an offset of the lower surface, not of its pole height.
        q = np.asarray(centre)
        _, z = self.sheet.at(q[..., 0], q[..., 1])
        if not np.isfinite(z).all():
            raise ValueError("Pose outside the paired surface")
        distance = self.tree.query(q, workers=1)[0]
        return RADIUS - np.where(q[..., 2] >= z, distance, -distance)


class _Rotated:
    """MuJoCo moves and solves IK in the lab. Contact stays in the tool grid."""

    def __init__(self, mount):
        self.A = mount.axes
        self.b = TOP + mount.center - self.A @ TOP
        start = TOP + mount.start
        lab = self.A @ start + self.b
        self.real = Robot(lab, location=lab, orientation=self.A @ ROT)
        self.arm = arm = self.real.arm
        # A final translational Newton step keeps the initial TCP within
        # Drive's 1e-6 mm criterion even on the steeper approaches. Preserve
        # the selected IK branch and its orientation.
        J = np.empty((6, arm.m.nv))
        mj.mj_jacSite(arm.m, arm.data, J[:3], J[3:], arm.site)
        arm.data.qpos[:] += np.linalg.solve(
            J, np.r_[(lab - arm.tip) * 0.001, np.zeros(3)]
        )
        mj.mj_forward(arm.m, arm.data)
        arm.ref = arm.data.qpos.copy()
        arm.ik.qpos[:] = arm.ref

    @property
    def position(self):
        return self.A.T @ (self.real.position - self.b)

    @property
    def joint_limited(self):
        return self.real.joint_limited

    def prepare(self, target, dt, response):
        v = self.real.prepare(self.A @ target + self.b, dt, response)
        self.inertia = self.A.T @ self.real.inertia @ self.A
        return self.A.T @ v

    def residual(self, dx, force):
        return self.A.T @ self.real.residual(self.A @ dx, self.A @ force)

    def advance(self, dx, force):
        p = self.real.advance(self.A @ dx, self.A @ force)
        return self.A.T @ (p - self.b)


class Machine(Sweep):
    """Reuse the production governor, retry loop, robot, motor and M1/2 cut.

    The flat rig's ±12 mm work box and thickness-based hole reporter are
    specific to the short coupon. The CT referee counts open columns directly.
    """

    def __init__(self, mount, *, curve=None, h=1 / 3):
        self.mount = mount
        self.target_surface = curve or mount
        case = self.case = Experiment(lamina=mount.wedge, fluted_law=SPACED)
        self.dt = DT
        start = TOP + mount.start
        robot = (
            _Rotated(mount) if mount.turn_deg > 1e-9 else Robot(start, location=start)
        )
        self.grid = g = specimen(
            case, h, profile=self.target_surface.profile, transform=mount.to_bone
        )
        self.columns = g.initial_mm > 0
        self.projected = self._projection()
        self.lateral = alarm_and_limit(case.layer_mm, case.fluted_law)
        self.axial = entry_limit(case.fluted_law)
        self.entry_until = -math.inf
        self.alarm, self.hold = self.axial
        self.drive = Drive(
            g,
            start,
            robot=robot,
            axis=(0.0, 0.0, -1.0),
            support=Support(alarm_n=self.alarm),
        )
        self.last = None
        self.through = None

    def _projection(self):
        # A second count clips the openings to the original anatomical window.
        # Transport the surface-area vector back to the unrotated CT frame.
        g = self.grid
        x, y = np.meshgrid(g.axes[0] - TOP[0], g.axes[1] - TOP[1], indexing="ij")
        _, z, _, _ = self.target_surface.profile(x, y)
        p = self.mount.to_bone(np.stack((x, y, z), axis=-1))
        gx, gy = np.gradient(z, g.h)
        r = self.mount.rotation[2]
        jac = np.abs(r[2] - gx * r[0] - gy * r[1])
        return np.where(self.columns & disk(p[..., 0], p[..., 1]), jac * g.h**2, 0.0)

    @property
    def fixed_area(self):
        return float(np.sum(self.projected[self.grid.remaining_mm < 1e-8]))

    @property
    def area(self):
        g = self.grid
        return float(np.count_nonzero(self.columns & (g.remaining_mm < 1e-8)) * g.h**2)

    def step(self, action, *, dt=None):
        dt = self.dt if dt is None else dt
        d, g = self.drive, self.grid
        v = np.asarray(action.velocity_mm_s)
        factor = self._govern(v)
        target = d.target + dt * factor * v
        if np.any(abs(target - TOP) > [2.0, 3.0, 28.0]):
            raise ValueError("Outside the CT work box")
        before = g.layer_mm3.copy()
        breaks = len(g.breaks)
        arm = d.robot.arm
        d.axis = self.mount.axes.T @ arm.data.xmat[arm.tool].reshape(3, 3)[:, 2]
        downward = -v[2] > math.hypot(v[0], v[1])
        entry = downward or g.elapsed < self.entry_until - 1e-9
        alarm, hold = self.axial if entry else self.lateral
        if d.support.alarm_n != alarm:
            d.support = replace(d.support, alarm_n=alarm)
        sample = d.step(target, dt, rpm=action.rpm)
        self.alarm, self.hold = alarm, hold
        if downward:
            self.entry_until = g.elapsed + ENTRY_RELEASE_S
        self.last = Tick(
            sample,
            factor,
            action,
            g.layer_mm3 - before,
            d.robot.joint_limited,
            len(g.breaks) > breaks,
            alarm,
        )
        return self.last


def stem_blocked(g, tip, axis):
    """A remaining cell centre behind the spherical shoulder inside the shaft.

    Use the actual muJoCo axis. The cropped candidates include all occupied
    voxels within one half pitch of the upper and lower cell boundaries.
    """
    from drillbench.studio.current import SHAFT

    lateral = math.hypot(*axis[:2])
    shoulder = math.sqrt(RADIUS**2 - SHAFT**2)
    z = tip[2] - shoulder * axis[2] - SHAFT * lateral
    k = max(0, math.floor((z - g.lo[2]) / g.h) - 1)
    if k >= g.shape[2]:
        return False
    hi = (g.axes[2][-1] + g.h - tip[2]) / max(0.05, -axis[2])
    rad = SHAFT + lateral * (hi + RADIUS) + 0.02
    i = np.flatnonzero(abs(g.axes[0] - tip[0]) <= rad)
    j = np.flatnonzero(abs(g.axes[1] - tip[1]) <= rad)
    if not len(i) or not len(j):
        return False
    cut = (slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1), slice(k, None))
    cells = g.field[cut] > 0.0
    if not np.any(cells):
        return False
    d = g.xyz[cut][cells] - tip
    d[:, 2] -= 0.5 * g.h * g.wear[cut][cells]
    along = -(d @ axis)
    return bool(
        np.any(
            (along >= shoulder) & (np.einsum("ij,ij->i", d, d) - along**2 < SHAFT**2)
        )
    )
