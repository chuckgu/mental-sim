"""Operational-space dynamics for the simulated M1 robot.

This model owns its MuJoCo data. M0 keeps its original controller and solver.
The 3x3 apparent inertia acts at the centre of the spherical tool.
"""

from functools import lru_cache
import numpy as np
import mujoco as mj

from ..spine.arm import Arm, build_model, ROT, BASE

HOME = np.array([-5.0, -8.0, 35.65])


def jacobian(arm):
    J = np.empty((3, arm.m.nv))
    mj.mj_jacSite(arm.m, arm.data, J, None, arm.site)
    return J


def inertia_kg(arm, J=None):
    """Λ=(J M⁻¹ Jᵀ)⁻¹, computed from MuJoCo's factored mass."""
    if J is None:
        J = jacobian(arm)
    B = np.empty_like(J)
    mj.mj_solveM(arm.m, arm.data, B, J)
    A = J @ B.T
    return np.linalg.inv(0.5 * (A + A.T))


@lru_cache(maxsize=1)
def fixture_inertia():
    # A frozen local linearisation only for reproducible coupon diagnostics.
    value = inertia_kg(Arm(build_model(), HOME))
    value.flags.writeable = False
    return value


class Robot:
    """A real MuJoCo plant for the offline task.

    The Cartesian PD uses the arm's 100 rad/s frequency and critical damping.
    A posture PD in the dynamic null space tracks the IK branch. Controller
    torques are clipped at the model's joint bounds inside the implicit solve.
    """

    def __init__(self, start, *, location=HOME, orientation=ROT, base=BASE):
        m = build_model()
        # There are no passive joint forces. Integrate velocity before
        # position, with PD and contact already implicit in the solved load.
        m.opt.integrator = mj.mjtIntegrator.mjINT_EULER
        self.offset = np.asarray(location) - start
        self.arm = Arm(m, np.asarray(location), orientation=orientation, base=base)
        self.trial = mj.MjData(m)
        self.inertia = inertia_kg(self.arm)
        self.applied_n = np.zeros(3)
        self.joint_limited = False
        self.servo_n = np.zeros(3)

    @property
    def position(self):
        return self.arm.tip - self.offset

    def prepare(self, target, dt, response):
        arm = self.arm
        d, m = arm.data, arm.m
        m.opt.timestep = self.dt = dt
        self.J = jacobian(arm)
        self.inertia = inertia_kg(arm, self.J)
        self.prev = self.position
        self.command = target - self.prev
        self.target = arm.setpoint(target + self.offset)
        self.k = 0.001 * self.inertia / response**2
        self.c = 0.002 * self.inertia / response
        self.scale = 0.001 * self.inertia / dt**2
        self.dv = self.k + self.c / dt
        mass = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, d, mass)
        self.inv = np.linalg.inv(mass)
        posture = ((self.target - d.qpos) / response**2 - 2.0 * d.qvel / response) / (
            1 + dt / response
        ) ** 2
        self.null = mass @ posture - self.J.T @ (self.inertia @ (self.J @ posture))
        self.bias = d.qfrc_bias.copy()
        self.bounds = m.actuator_ctrlrange.T
        return 1000.0 * (self.J @ d.qvel)

    def _control(self, dx):
        servo = self.k @ self.command - self.dv @ dx
        tau = self.bias + self.null + self.J.T @ servo
        return servo, tau, np.clip(tau, *self.bounds)

    def residual(self, dx, force):
        # Inverse dynamics predictor, including finite rotation in the
        # kinematic endpoint. A six-joint velocity update is inexpensive.
        arm = self.arm
        d = arm.data
        _, _, tau = self._control(dx)
        acc = self.inv @ (tau - self.bias + self.J.T @ force)
        self.trial.qpos[:] = d.qpos + self.dt * (d.qvel + self.dt * acc)
        mj.mj_kinematics(arm.m, self.trial)
        tip = (
            self.trial.xpos[arm.tool]
            + arm.tcp * self.trial.xmat[arm.tool].reshape(3, 3)[:, 2]
        )
        real = tip * 1000.0 + arm.base - self.offset - self.prev
        return self.scale @ (dx - real)

    def advance(self, dx, force):
        arm = self.arm
        d, m = arm.data, arm.m
        self.servo_n, wanted, tau = self._control(dx)
        self.applied_n = force.copy()
        self.joint_limited = bool((wanted != tau).any())
        d.ctrl[:] = tau
        d.qfrc_applied.fill(0.0)
        mj.mj_applyFT(
            m, d, force, np.zeros(3), d.site_xpos[arm.site], arm.tool, d.qfrc_applied
        )
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if (
            d.ncon
            or not np.isfinite(d.qpos).all()
            or np.any(np.abs(d.qpos) > m.jnt_range[:, 1])
        ):
            raise RuntimeError("M1 plant outside joint envelope")
        if np.linalg.norm(self.position - self.prev - dx) > 1.0e-8:
            raise RuntimeError("MuJoCo and the contact solve disagree")
        arm.ref = self.target
        return self.position
