"""Small deterministic baselines, with separate observation signatures."""

import cv2 as cv
import numpy as np


def red_area(rgb):
    # Measure red-dominant pixels on the camera image. No geometry, timestamps
    # or auxiliary observations are passed into this detector.
    r, g, b = cv.split(cv.resize(rgb, (240, 240), interpolation=cv.INTER_AREA).astype("f"))
    return float(np.mean((r > 85) & (r > 1.6 * g) & (r > 1.6 * b)) * 100.0)


class Script:
    kind = "clock"

    def __init__(self):
        self.n = 0

    def act(self):
        self.n += 1
        return "advance" if self.n <= 40 else "withdraw"


class FixedStop:
    kind = "clock"

    def __init__(self):
        self.n = 0

    def act(self):
        self.n += 1
        if self.n <= 28:
            return "advance"
        if self.n <= 30:
            return "brake"
        if self.n <= 36:
            return "heat"
        return "withdraw"


class RGB:
    kind = "rgb"

    def __init__(self):
        self.n = 0
        self.trigger = None

    def act(self, image):
        self.n += 1
        if self.trigger is None:
            if self.n > 37:
                return "withdraw"
            if red_area(image) > 0.12:
                self.trigger = self.n
            else:
                return "advance"
        age = self.n - self.trigger
        if age < 2:
            return "brake"
        if age < 8:
            return "heat"
        return "withdraw"


class StatePolicy:
    kind = "state"

    def __init__(self):
        self.stop = False
        self.retract = False

    def act(self, s):
        self.stop |= s.coverage >= 0.98 or s.overcut > 0
        if not self.stop:
            return "creep" if s.coverage > 0.953 else "advance"
        if s.rotor > 0.05:
            return "brake"
        if s.opening < 0.025 or s.current_heat > 2.25:
            self.retract = True
        return "withdraw" if self.retract else "heat"


class Approach:
    # Only the simulated robot's axial position, with no channel, target or
    # delay labels. Synthetic fixture coordinates.
    kind = "position"

    def __init__(self):
        self.age = 0

    def act(self, z):
        if not self.age:
            if z > 31.45:
                return "advance"
            if z > 28.45:
                return "trim"
            if z > 28.05:
                return "creep"
        self.age += 1
        if self.age <= 2:
            return "brake"
        if self.age <= 8:
            return "heat"
        return "withdraw"


BASELINES = {"script": Script, "fixed": FixedStop, "rgb": RGB, "state": StatePolicy}
POLICIES = {**BASELINES, "approach": Approach}


def decide(policy, env):
    if policy.kind == "clock":
        return policy.act()
    if policy.kind == "rgb":
        return policy.act(env.observe())
    if policy.kind == "position":
        return policy.act(float(env.world.arm.tip[2]))
    if policy.kind == "state":
        return policy.act(env.state())
    raise ValueError("Unsupported policy")


class CommandQueue:
    """Start on receipt, then optionally hold each new command one extra period."""

    def __init__(self, lag=0):
        if type(lag) is not int or lag not in (0, 1):
            raise ValueError("Invalid delay")
        self.lag = lag
        self.last = None

    def push(self, request):
        applied = self.last if self.lag and self.last is not None else request
        self.last = request
        return applied
