"""What the endoscope sees of a running chamber, for a policy that must look.

Same renderer as the replay. A policy receives pixels only. Tissue names,
depth and the optical meter of the referee never leave this module.
"""

from functools import partial

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from ..scope.optics import APERTURE, SIZE, Scope, project
from ..scope.sim import develop
from .bleed import Frame
from .burr import STILL_RPM, fluted
from .cloud import ASPIRATED
from .facies import dress, powder
from .lamina import TOP
from .mill_replay import surface
from .rig import instruments, shaft_radius
from .wet_replay import cannula, settlement, submerged

WIDTH = 360


def pixel(points):
    """Image position of specimen points in mm, by the public calibration."""
    uv, _ = project(np.asarray(points, float).reshape(-1, 3) + TOP)
    return (uv + 0.5) * WIDTH / SIZE - 0.5


def inside():
    """Pixels within the round field of view."""
    size = (WIDTH, WIDTH)
    mask = cv.resize(APERTURE.astype("f"), size, interpolation=cv.INTER_AREA)
    return mask > 0.999


def snapshot(bath):
    """The packets still in the water, as the replay stores them."""
    p = bath.state()
    ids = np.flatnonzero(p.status < ASPIRATED).astype(np.int32)
    return Frame(
        ids,
        p.position_mm[ids],
        p.status[ids].astype("u1"),
        None,
        np.empty((0, 0, 3), np.float32),
        bath.blood.concentration.numpy().astype(np.float32),
        bath.fluid.box.pitch,
    )


class Eye:
    def __init__(self, bath, phantom, *, scope=None):
        self.bath = bath
        self.scope = scope or Scope(material=False, device=str(bath.fluid.device))
        self.soft = phantom.parts()
        mill = bath.tape.trial.world.grid.mill
        self.tool = self.still = instruments("drill", mill.radius, 1.0, 37.0)
        if mill.burr == "fluted":
            head = fluted(mill.radius, mill.edges, shaft_radius(mill.radius))
            self.still = [head, *self.tool[1:]]

    def full(self, snap=None):
        """The picture at the size of the renderer, 8-bit RGB."""
        b, scope = self.bath, self.scope
        world = b.tape.trial.world
        frame = world.frame()
        rpm = float(b.rotor()[1])
        snap = snap or snapshot(b)
        bone = settlement(b.source, snap, surface(world.grid, frame))[0]
        turn = Rotation.from_quat(frame.pose[-1, 3:])
        rot, tip = turn.as_matrix(), world.drive.tip.copy()
        parts = [bone, *self.soft]
        for v, faces, n, tags in self.still if rpm < STILL_RPM else self.tool:
            parts.append((v @ rot.T + tip, faces, n @ rot.T, tags))
        parts.append(cannula(b.motion.mouth))
        paint = partial(
            dress,
            tip=tip,
            axis=turn.apply([0.0, 0.0, 1.0]),
            radius=world.grid.mill.radius,
            lamina=world.case.lamina,
            turning=rpm >= STILL_RPM,
            dust=powder(b.source, snap, scope.device),
        )
        paint = self._over(paint, bone)
        return develop(
            submerged(scope, parts, tip, rpm, b.time_s, b.source, snap, paint)[0]
        )

    def _over(self, paint, bone):
        """What a task adds to the painted surfaces, before the water."""
        return paint

    def __call__(self):
        image = cv.resize(self.full(), (WIDTH, WIDTH), interpolation=cv.INTER_AREA)
        image.flags.writeable = False
        return image
