"""Offline torque-driven UR5e. Public methods use mm, MuJoCo uses SI."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from .anatomy import ASSETS

DT = .002
TCP = .215
BASE = np.array([134., -492., -55.])
ROT = np.diag([1.,-1.,-1.])


def build_model(tcp=TCP, yaw=0.0):
    root = ET.parse(ASSETS/"ur5e/ur5e.xml")
    root.find("compiler").set("meshdir",str(ASSETS/"ur5e/assets"))
    if yaw:
        half = np.deg2rad(yaw) / 2
        root.find(".//body[@name='base']").set("quat", f"{np.sin(half)} 0 0 {-np.cos(half)}")
    wrist = root.find(".//body[@name='wrist_3_link']")
    tool = ET.SubElement(wrist,"body",name="handpiece",pos="0 0.1 0",quat="-1 1 0 0")
    ET.SubElement(tool,"inertial",pos="0 0 0.082",mass="0.28",diaginertia="0.00056 0.00056 0.00006")
    ET.SubElement(tool,"site",name="burr",pos=f"0 0 {tcp}")
    m = mj.MjModel.from_xml_string(ET.tostring(root.getroot(), encoding="unicode"))
    m.opt.timestep = DT
    # Replace Menagerie's position servos by torque inputs, retaining force limits.
    m.actuator_gainprm[:,0] = 1
    m.actuator_biasprm[:] = 0
    m.actuator_ctrlrange[:] = m.actuator_forcerange
    return m


class Arm:
    def __init__(self, model, start, *, orientation=ROT, base=BASE):
        self.base = base.copy()
        self.tcp = float(model.site("burr").pos[2])
        self.orientation = orientation.copy()
        self.m = model
        self.data, self.ik = mj.MjData(model), mj.MjData(model)
        self.site = model.site("burr").id
        self.tool = model.body("handpiece").id
        self.jac = np.zeros((6,6))
        # A moment about the TCP in world coordinates. Default fixtures apply
        # a force at the TCP alone. Off-axis contact studies also set this.
        self.contact_moment_nm = np.zeros(3)
        self.ik.qpos[:] = model.key_qpos[0]
        self.ref = self.setpoint(start, 40)
        self.data.qpos[:] = self.ref
        mj.mj_forward(model, self.data)

    def setpoint(self, p, count=3):
        target = (p-self.base)*.001
        for _ in range(count):
            mj.mj_kinematics(self.m,self.ik)
            mj.mj_comPos(self.m,self.ik)
            site = self.ik.xpos[self.tool]+self.tcp*self.ik.xmat[self.tool].reshape(3,3)[:,2]
            rot = self.orientation @ self.ik.xmat[self.tool].reshape(3,3).T
            err = np.array([*(target-site), (rot[2,1]-rot[1,2])*.5,
                            (rot[0,2]-rot[2,0])*.5,(rot[1,0]-rot[0,1])*.5])
            if err@err<1e-17:
                break
            mj.mj_jac(self.m,self.ik,self.jac[:3],self.jac[3:],site,self.tool)
            dq = np.linalg.solve(self.jac,err)
            self.ik.qpos[:] += np.clip(dq,-.2,.2)
        if err@err>1e-9 or np.any(np.abs(self.ik.qpos)>self.m.jnt_range[:,1]):
            raise ValueError("IK outside working envelope")
        return self.ik.qpos.copy()

    @property
    def tip(self):
        return self.data.site_xpos[self.site]*1000+self.base

    def step(self, target, force):
        d, m = self.data, self.m
        q = self.setpoint(target)
        # Computed-torque PD tracking, no cancellation of the contact load.
        acc = 100.**2*(q-d.qpos)+200.*((q-self.ref)/DT-d.qvel)
        self.ref = q
        tau = np.empty(6)
        mj.mj_mulM(m,d,tau,acc)
        d.ctrl[:] = np.clip(d.qfrc_bias+tau,*m.actuator_forcerange.T)
        d.qfrc_applied.fill(0.)
        mj.mj_applyFT(m,d,force,self.contact_moment_nm,d.site_xpos[self.site],self.tool,d.qfrc_applied)
        mj.mj_step(m,d)
        mj.mj_forward(m,d)
        if d.ncon or not np.isfinite(d.qpos).all() or np.any(np.abs(d.qpos)>m.jnt_range[:,1]):
            raise RuntimeError("Unexpected arm contact or state outside joint limits")

    def transforms(self):
        d = self.data
        # xyzw quaternions for WebGL, world-space translations in mm
        return np.c_[d.xpos[1:]*1000+self.base,d.xquat[1:][:,[1,2,3,0]]].round(7).tolist()
