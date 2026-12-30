"""Render a deterministic 60 Hz camera, driven by completed 500 Hz world ticks."""

import cv2 as cv
import numpy as np

from ..coupled.sim import DT, END, FORKS, Case, World, command
from .flow import VOL, Transport
from .optics import R2, SIZE

FPS = 60
TICKS = np.arange(END * FPS // 500 + 1) * 500 // FPS
FORK = FORKS["edge"]
RUNS = {
    "advance": ("advance", False),
    "halt": ("stop", False),
    "flush": ("advance", True),
    "both": ("stop", True),
}
IRIS = np.clip((1.0 - R2) * 42.0, 0, 1)
WINDOW = IRIS * np.exp(-0.20 * R2)
GAIN = WINDOW[:, :, None] * np.float32([188.0, 192.0, 207.0])
BASE_WASH = 0.08


class Trial:
    def __init__(self, scene, seed=7, dye=True):
        self.world = World(scene, Case(proximity=1.0))
        self.flow = Transport(seed, dye=dye)
        self.phase = 0.0
        self.wash = BASE_WASH
        self.history = [self.world.measure()]

    def step(self, target, action, flush):
        w = self.world
        if not w.tick < target <= w.tick + 10:
            raise ValueError("Use consecutive camera times")
        first = len(w.stock.removed)
        while w.tick < target:
            w.step(*command(w.tick + 1, action, FORK))
            self.history.append(w.measure())
            self.phase += w.rotor * DT * 10.5
            setpoint = 1.0 if flush and w.tick > FORK else BASE_WASH
            self.wash += (setpoint - self.wash) * (-np.expm1(-DT / 0.09))
        removed = w.stock.xyz.reshape(-1, 3)[w.stock.removed[first:]]
        self.flow.step(w.tick * DT, removed, w.rotor, self.wash)
        assert np.isclose(self.flow.issued[0], len(w.stock.removed) * VOL)
        assert np.allclose(self.flow.issued, self.flow.out + self.flow.mass(), atol=1.0e-8)


def develop(rgb):
    # Causal, fixed exposure and local veiling glare.
    v = cv.GaussianBlur(rgb, (0, 0), 0.97)
    bright = cv.resize(np.maximum(v - 0.85, 0), (SIZE // 6, SIZE // 6), interpolation=cv.INTER_AREA)
    glow = cv.resize(cv.GaussianBlur(bright, (0, 0), 2.8), (SIZE, SIZE))
    # Fixed low contrast response with a small flare pedestal in the aperture.
    return np.clip((v + glow * 0.46) * GAIN + 17 * IRIS[:, :, None], 0, 255).astype("u1")
