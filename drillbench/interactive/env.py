"""10 Hz feedback loop. The policy gets a copy of pixels or a state tuple."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates

from ..coupled.sim import DT, START, Scene, World
from ..scope.flow import VOL, Surface, fluid
from ..scope.optics import APERTURE, CAM, FOCAL, R2, SIZE, K, Scope
from ..scope.sim import TICKS, develop
from ..transfer.scene import Geometry
from .fixture import Fixture
from .thermal import ORIGIN, STEP, Channel

HZ = 10
HORIZON = 56
# feed velocity, spindle, irrigation setpoint, heat request
ACTIONS = {
    "trim": (-2.0, 1, 0.08, False),
    "advance": (-4.0, 1, 0.08, False),
    "creep": (-1.0, 1, 0.08, False),
    "brake": (0.0, 0, 0.08, False),
    "rinse": (0.0, 0, 1.0, False),
    "heat": (0.0, 0, 0.08, True),
    "withdraw": (20.0, 0, 1.0, False),
}
Y, X = np.mgrid[:SIZE, :SIZE].astype("f")
S = (1.0 + K * R2) / FOCAL
RAYS = (
    ((X - (SIZE - 1) / 2) * S)[:, :, None] * CAM.axes[0]
    + ((Y - (SIZE - 1) / 2) * S)[:, :, None] * CAM.axes[1]
    + CAM.axes[2]
).astype("f")


@dataclass(frozen=True)
class State:
    coverage: float
    overcut: float
    breached: bool
    opening: float
    rotor: float
    tip_z: float
    current_heat: float


class Rig:
    """Shared constant data and render buffers. Use sequentially on one thread."""

    def __init__(self):
        cv.setNumThreads(2)
        self.scene = Scene()
        self.geometry = Geometry(self.scene)
        self.camera = Scope()

    def expose(self, env):
        w = env.world
        geom = env.geo.compose(w, surface_filter=env.smooth)
        rgb, depth, ids = self.camera.render(geom, w.arm.tip, env.phase, w.rotor)
        ch = env.channel
        if ch.peak:
            view = (ids == 25) | (ids == 23)
            pts = CAM.origin + RAYS[view] * depth[view, None]
            uvw = ((pts - ORIGIN) / STEP).T
            dose = map_coordinates(ch.dose, uvw, order=1)
            stain = (0.58 * np.clip(dose / 0.48, 0.0, 1.0))[:, None]
            rgb[view] += stain * (np.array([0.32, 0.145, 0.083]) - rgb[view])
        observed, tr, _ = fluid(rgb, depth, ch.flow)
        env.tip_px = int(np.count_nonzero((ids == 91) & APERTURE))
        env.transmission = float(tr[APERTURE].mean())
        return develop(observed)


class Episode:
    def __init__(self, rig, seed=0):
        self.rig = rig
        self.reset(seed)

    def reset(self, seed=0):
        from copy import copy

        self.spec = spec = Fixture.draw(seed)
        scene = spec.scene(self.rig.scene)
        self.geo = copy(self.rig.geometry)
        self.geo.scene = scene
        self.world = World(scene, spec.case)
        self.channel = Channel(spec, self.world.stock)
        self.smooth = Surface()
        self.k = 0
        self.phase = 0.0
        self.wash = 0.08
        self.peak_transfer = 0.0
        self.load_ticks = 0
        self.contact_ticks = 0
        self.substeps = []
        self.rgb = self.rig.expose(self)
        return self.observe()

    @property
    def done(self):
        return self.k >= HORIZON

    def observe(self):
        return self.rgb.copy()

    def state(self):
        w, c = self.world, self.channel
        return State(
            w.stock.hit / w.scene.goal,
            w.stock.spill * VOL,
            c.opened is not None,
            c.open_fraction,
            float(w.rotor),
            float(w.arm.tip[2]),
            float(c.temp.max()),
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is complete")
        if type(action) is not str or action not in ACTIONS:
            raise ValueError("Invalid action")
        w, c = self.world, self.channel
        velocity, drive, wash, heat = ACTIONS[action]
        for n in range(self.k * 6 + 1, self.k * 6 + 7):
            start = len(w.stock.removed)
            while w.tick < TICKS[n]:
                z = max(22.8, min(START[2], w.target[2] + velocity * DT))
                w.step(z, drive)
                self.phase += w.rotor * DT * 10.5
                self.wash += (wash - self.wash) * (-np.expm1(-DT / 0.09))
                load = w.layers.transferred
                self.peak_transfer = max(self.peak_transfer, load)
                self.load_ticks += int(load > 1e-8)
                self.contact_ticks += int(w.load > 1e-8)
                self.substeps.append(
                    (
                        w.tick,
                        action,
                        float(w.arm.tip[2]),
                        float(w.rotor),
                        len(w.stock.removed),
                        w.stock.hit,
                        w.stock.spill,
                        w.load,
                        load,
                    )
                )
            removed = w.stock.removed[start:]
            xyz = w.stock.xyz.reshape(-1, 3)[removed]
            c.step(w.tick * DT, removed, xyz, w.arm.tip, w.rotor, self.wash, heat)
        self.k += 1
        self.rgb = self.rig.expose(self)
        return self.observe()

    def diagnostics(self):
        w = self.world
        state = self.state()
        ch = self.channel
        flow = ch.flow
        active = flow.mass()
        return dict(
            step=self.k,
            t=self.k / HZ,
            tip=state.tip_z,
            rotor=state.rotor,
            coverage=state.coverage * 100,
            cut=len(w.stock.removed) * VOL,
            spill=state.overcut,
            force=float(w.layers.transferred),
            peak_force=float(self.peak_transfer),
            contact_ms=self.contact_ticks * 2,
            load_ms=self.load_ticks * 2,
            sac_mm=float(w.layers.u[w.layers.graph.region[50]].max()),
            transmission=self.transmission * 100,
            tip_px=self.tip_px,
            open_s=ch.opened,
            breached_cells=int(ch.broken.sum()),
            opening=state.opening * 100,
            source=ch.rate,
            issued=float(flow.issued[1]),
            active=float(active[1]),
            out=float(flow.out[1]),
            dust=float(active[0]),
            dust_out=float(flow.out[0]),
            heat=state.current_heat,
            heat_s=ch.pulse_time,
            blocked_s=ch.rejected_time,
            peak_heat=ch.peak,
            dose=float(ch.dose.max()),
            wash=self.wash,
        )

    def snapshot(self):
        """Keep integration, particles, thermal fields, RNG and observation together."""
        from copy import deepcopy

        keys = (
            "k",
            "phase",
            "wash",
            "peak_transfer",
            "load_ticks",
            "contact_ticks",
            "substeps",
            "channel",
            "rgb",
            "tip_px",
            "transmission",
        )
        return self.world.snapshot(), deepcopy({k: getattr(self, k) for k in keys})

    def restore(self, snapshot):
        from copy import deepcopy

        state, extra = snapshot
        self.world.restore(state)
        for name, value in deepcopy(extra).items():
            setattr(self, name, value)
        return self.observe()
