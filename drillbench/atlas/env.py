"""Feedback simulation in a translated RSP fixture. Offline research only."""

from copy import deepcopy
from functools import lru_cache

import cv2 as cv
import mujoco as mj
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates

from ..interactive.env import RAYS
from ..scope.flow import Surface, fluid
from ..scope.optics import APERTURE, CAM, Scope
from ..scope.sim import develop
from ..spine.anatomy import LO, RADIUS, STEP, VOL, Stock
from ..spine.arm import DT, ROT, Arm, build_model
from ..transfer.scene import part
from .geometry import SurfaceCache
from .network import DX, ORIGIN, Network
from .scans import Bone
from .soft import Tissue

TOOLS = {"drill": RADIUS, "probe": 0.73, "blade": 0.45}
HOME = np.array([-5.0, -8.0, 39.0])
MAX_STEPS = 105
VECTORS = {
    "drill": (0, 0, -4),
    "fine": (0, 0, -1),
    "lower": (0, 0, -7),
    "lift": (0, 0, 18),
    "left": (-3, 0, 0),
    "right": (3, 0, 0),
    "cranial": (0, 3, 0),
    "caudal": (0, -3, 0),
    "hold": (0, 0, 0),
    "rinse": (0, 0, 0),
    "heat": (0, 0, 0),
    "slice": (-3, 0, 0),
}
SWAP = {"mount_" + k: k for k in TOOLS}
ACTIONS = tuple(VECTORS) + tuple(SWAP)


@lru_cache
def instruments(tool):
    r = TOOLS[tool]
    ball = (
        trimesh.creation.box([0.42, 1.7, 1.6])
        if tool == "blade"
        else trimesh.creation.icosphere(3, r)
    )
    shaft = trimesh.creation.cylinder(min(r * 0.75, 1.08), 37.0, sections=36)
    shaft.apply_translation([0, 0, -18.5])
    return [part(m.vertices, m.faces, k) for m, k in [(ball, 91), (shaft, 92)]]


class Lab:
    def __init__(self, loader=Bone):
        cv.setNumThreads(2)
        self.robot = build_model()
        self.scope = None
        self.get = lru_cache(4)(lambda code: SurfaceCache(loader(code)))

    def render(self, e):
        if self.scope is None:
            self.scope = Scope(material=False)
        w = e
        arrays = w.geo.compose(w, w.smooth)
        rgb, z, tags = self.scope.render(arrays, w.arm.tip, w.phase, w.rotor)
        if getattr(w, "capture_geometry", False):
            w.depth, w.tags = z, tags
        bone = (tags == 23) | (tags == 25)
        # Sample only the visible first hit, never through the tool.
        p = CAM.origin + RAYS[bone] * z[bone, None]
        hu = map_coordinates(w.bone.hu, (p + w.bone.center).T, order=1)
        shade = np.clip((hu.astype("f") - 350.0) / 1700.0, -0.16, 0.15)
        rgb[bone] *= 1 + shade[:, None]
        if w.network.peak:
            dose = map_coordinates(w.network.dose, ((p - ORIGIN) / DX).T, order=1)
            rgb[bone] += np.clip(dose[:, None], 0, 0.6) * ([0.35, 0.14, 0.084] - rgb[bone])
        if w.tool != "drill":
            rgb[tags == 91] *= [0.75, 0.93, 1.25] if w.tool == "probe" else [1.2, 1.15, 0.92]
        observed, tr, _ = fluid(rgb, z, w.network.flow)
        w.visible = int(((tags == 91) & APERTURE).sum())
        w.transmission = float(tr[APERTURE].mean() * 100.0)
        w.rgb = develop(observed)


class Episode:
    def __init__(self, lab, code="005", render=True, *, start=HOME, orientation=ROT):
        self.lab = lab
        self.geo = lab.get(code)
        self.bone = self.geo.b
        self.tissue = self._make_tissue()
        self.arm = self._make_arm(start, orientation)
        self.network = self._make_network()
        self.stock = self._make_stock()
        self.smooth = Surface()
        self.tool = "drill"
        self.target = start.copy()
        self.force = np.zeros(3)
        self.mesh_count = -1
        self.k = self.tick = self.swaps = self.blocked = 0
        self.calibration = 1.0
        self.rotor = self.phase = self.peak_force = 0.0
        self.wash = 0.08
        self.visible = self.transmission = self.rgb = None
        self.last = "reset"
        self.status = "ok"
        self.pending = "hold"
        self.history = []
        if render:
            lab.render(self)

    def observe(self):
        if self.rgb is None:
            self.lab.render(self)
        return self.rgb.copy()

    def tool_mesh(self):
        rot = self.arm.data.xmat[self.arm.tool].reshape(3, 3)
        for v, f, n, k in instruments(self.tool):
            yield part(v @ rot.T + self.arm.tip, f, k, n @ rot.T)

    def record(self):
        n = self.network
        t = self.tissue
        a = n.flow.mass()
        return dict(
            step=self.k,
            time=self.tick * DT,
            command=self.last,
            tool=self.tool,
            status=self.status,
            x=float(self.arm.tip[0]),
            y=float(self.arm.tip[1]),
            z=float(self.arm.tip[2]),
            rotor=float(self.rotor),
            resistance=self.calibration,
            cells=len(self.stock.removed),
            cut=len(self.stock.removed) * VOL,
            spill=self.stock.spill * VOL,
            coverage=100.0 * self.stock.hit / int(self.bone.goal.sum()),
            force=float(np.linalg.norm(self.force)),
            peak_n=self.peak_force,
            protected_n=t.protected if hasattr(t, "protected") else 0.0,
            peak_protected=t.peak_load,
            muscle=t.motion(71),
            ligament=t.motion(63),
            sac=t.motion(50),
            nerve=t.motion(53),
            muscle_cut=int((~t.active & (t.ids == 71)).sum()),
            ligament_cut=int((~t.active & (t.ids == 63)).sum()),
            dx_peak=float(t.peak[0]),
            dy_peak=float(t.peak[1]),
            dz_peak=float(t.peak[2]),
            openings=int(n.broken.sum()),
            opened=n.opened,
            leak=n.rate,
            issued=float(n.flow.issued[1]),
            active=float(a[1]),
            drained=float(n.flow.out[1]),
            dust=float(a[0]),
            dust_out=float(n.flow.out[0]),
            balance=n.max_balance,
            heat=float(n.temp.max()),
            peak_heat=n.peak,
            heating_s=n.energy,
            nerve_heat=float(n.peaks[5]),
            swaps=self.swaps,
            blocked=self.blocked,
            transmission=self.transmission,
            tip_px=self.visible,
        )

    def _make_tissue(self):
        return Tissue(self.bone)

    def _make_arm(self, start, orientation):
        return Arm(self.lab.robot, start, orientation=orientation)

    def _make_network(self):
        return Network(self.bone)

    def _make_stock(self):
        return Stock(self.bone)

    def _radius(self):
        return TOOLS[self.tool]

    def _tool_force(self, reaction):
        return reaction + self.tissue.force

    def _resistance(self, ix):
        return float(np.clip(0.84 + 0.00045 * self.bone.intensity[ix], 0.72, 1.4))

    def _tissue_step(self, tip, r, move):
        if self.tick % 5 == 0:
            self.tissue.step(tip, r, move == "slice")

    def _blocked(self, target, r, move, spin, v):
        # A non-cutting tip cannot simply advance through intact stock.
        if not spin and move not in ("lift", "hold", "rinse", "heat") and np.any(v):
            center = np.rint((target - LO) / STEP).astype(int)
            sl = tuple(slice(max(0, c - 6), c + 7) for c in center)
            return np.any(
                (self.stock.field[sl] >= 0.5)
                & (((self.stock.xyz[sl] - target) ** 2).sum(-1) < (0.87 * r) ** 2)
            )
        return False

    def _next_target(self, v):
        return np.clip(self.target + v * DT, [-7.4, -9.8, 17.0], [-3.8, -6.2, 39.0])

    def step(self, request, *, lag=0, render=True):
        if self.k >= MAX_STEPS:
            raise RuntimeError("Finished")
        if (
            type(request) is not str
            or request not in ACTIONS
            or type(lag) is not int
            or lag not in (0, 1)
        ):
            raise ValueError("Command")
        action = self.pending if lag else request
        self.pending = request
        self.last = action
        self.status = "ok"
        if action in SWAP:
            if self.arm.tip[2] < 38.5 or self.rotor > 0.05:
                self.status = "park"
            elif self.tool != SWAP[action]:
                self.tool = SWAP[action]
                self.swaps += 1
        if (
            (action in ("drill", "fine") and self.tool != "drill")
            or (action == "slice" and self.tool != "blade")
            or (action == "heat" and self.tool != "probe")
        ):
            self.status = "tool"
        if self.status != "ok":
            self.blocked += 1
        move = action if self.status == "ok" and action in VECTORS else "hold"
        v = np.asarray(VECTORS[move])
        spin = float(move in ("drill", "fine"))
        wash = 1.0 if move == "rinse" else 0.08
        sample = getattr(self, "_sample_mechanics", None)
        snapshot = getattr(self, "_snapshot", None)
        for i in range(self.k * 6 + 1, self.k * 6 + 7):
            start = len(self.stock.removed)
            boundary = i * 500 // 60
            while self.tick < boundary:
                target = self._next_target(v)
                tip = self.arm.tip
                ix = tuple(np.rint((tip - LO) / STEP).astype(int))
                resistance = self._resistance(ix)
                self.calibration = resistance
                r = self._radius()
                if self._blocked(target, r, move, spin, v):
                    target = self.target
                    self.status = "bone"
                self.target = target
                self.arm.step(self.target, self.force)
                self.rotor += (spin - self.rotor) * (-np.expm1(-DT / 0.055))
                self.wash += (wash - self.wash) * (-np.expm1(-DT / 0.09))
                self.phase += self.rotor * 10.5 * DT
                self.tick += 1
                tip = self.arm.tip
                self._tissue_step(tip, r, move)
                if self.tool == "drill":
                    reaction = self.stock.contact(tip, self.rotor, resistance, DT)
                else:
                    reaction = np.zeros(3)
                self.force = self._tool_force(reaction)
                self.peak_force = max(self.peak_force, float(np.linalg.norm(self.force)))
                if sample is not None:
                    sample(self, request)
                if snapshot is not None and self.tick != boundary:
                    snapshot(self, request)
            self.network.step(self, self.stock.removed[start:], move == "heat")
            if snapshot is not None:
                snapshot(self, request)
        if self.status == "bone":
            self.blocked += 1
        self.k += 1
        self.rgb = self.visible = self.transmission = None
        if render:
            self.lab.render(self)
        self.history.append(dict(request=request, **self.record()))
        return self.history[-1]

    def snapshot(self):
        spec = mj.mjtState.mjSTATE_INTEGRATION
        engine = np.empty(mj.mj_stateSize(self.arm.m, spec))
        mj.mj_getState(self.arm.m, self.arm.data, engine, spec)
        memo = {id(self.bone): self.bone, id(self.stock.xyz): self.stock.xyz}
        plain = {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("arm", "lab", "geo", "bone", "patch", "mesh_count")
        }
        return (
            self,
            engine,
            self.arm.ref.copy(),
            self.arm.ik.qpos.copy(),
            self.arm.orientation.copy(),
            deepcopy(plain, memo),
        )

    def restore(self, saved):
        owner, engine, ref, ik, orientation, plain = saved
        if owner is not self:
            raise ValueError("Snapshot belongs to another episode")
        mj.mj_setState(self.arm.m, self.arm.data, engine, mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(self.arm.m, self.arm.data)
        self.arm.ref[:] = ref
        self.arm.ik.qpos[:] = ik
        self.arm.orientation[:] = orientation
        self.__dict__.update(
            deepcopy(plain, {id(self.bone): self.bone, id(plain["stock"].xyz): self.stock.xyz})
        )
        self.mesh_count = -1
