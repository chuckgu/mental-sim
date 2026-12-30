"""Contact experiment only. Integrate over the actual rectangular liquid domain.

Keep the original rigid benchmark renderer and all its imports frozen. Here
the wet box has one ghost cell at each end of each axis. Reuse the referee's
fixed-point optical support for fines and the common display model for light.
"""

from functools import partial
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..engine import wp
from ..scope.optics import APERTURE, CAM, FOCAL, K, SIZE
from ..scope.sim import develop
from ..transfer.scene import combine
from . import veil
from .burr import STILL_RPM
from .cloud import DEPOSITED, MINERAL, SUSPENDED
from .eye import Eye, snapshot
from .facies import dress, powder
from .lamina import TOP
from .mill_replay import surface
from .visibility import Aperture, ROOF_MM, SUPPORT_MM, _spread
from .wet_replay import CANNULA, cannula, settlement


def wet(snap, box):
    return (snap.status == SUSPENDED) & veil.below_roof(snap.xyz, -box.lower[2])


@wp.kernel
def _density(
    bins: wp.array4d(dtype=wp.int64),
    factor: float,
    mineral: wp.array3d(dtype=float),
    marrow: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    mineral[i, j, k] = float(bins[0, i, j, k]) * factor
    marrow[i, j, k] = float(bins[1, i, j, k]) * factor


def _haze(source, snap, f):
    chosen = wet(snap, f.box) & (source.diameter_mm[snap.ids] < veil.FINE_MM)
    ids = snap.ids[chosen]
    dust, fat = (wp.zeros(f.box.shape, dtype=float) for _ in range(2))
    if len(ids):
        area = (
            np.where(source.phase[ids] == MINERAL, 1.5, -1.5)
            * source.volume_mm3[ids]
            / source.diameter_mm[ids]
        )
        bins = wp.zeros((2, *f.box.shape), dtype=wp.int64)
        lost = wp.zeros(1, dtype=int)
        # Suspended, unsampled packets can write only the first two channels.
        wp.launch(
            _spread,
            len(ids),
            inputs=[
                wp.array(snap.xyz[chosen], dtype=wp.vec3),
                wp.full(len(ids), SUSPENDED, dtype=int),
                wp.array(np.rint(area * Aperture.scale), dtype=wp.int64),
                wp.zeros(len(ids), dtype=int),
                f.origin,
                f.box.pitch,
                SUPPORT_MM,
                float(-f.box.lower[2] - ROOF_MM),
                f.kind,
                bins,
                lost,
            ],
            record_tape=False,
        )
        wp.launch(
            _density,
            f.box.shape,
            inputs=[
                bins,
                1.0 / (Aperture.scale * f.box.pitch**3),
                dust,
                fat,
            ],
            record_tape=False,
        )
        if lost.numpy()[0]:
            raise RuntimeError("Unassigned optical area in the compliant chamber")
    return dust, fat


@wp.kernel
def _portrait(
    eye: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    focal: float,
    warp_k: float,
    width: int,
    low: wp.vec3,
    h: float,
    step: float,
    dust: wp.array3d(dtype=float),
    fat: wp.array3d(dtype=float),
    blood: wp.array3d(dtype=float),
    depth: wp.array(dtype=float),
    pale: wp.vec3,
    ochre: wp.vec3,
    stain: wp.vec3,
    deep: wp.vec3,
    tau: wp.array(dtype=float),
    length: wp.array(dtype=float),
    scatter: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    x = float(i % width) + 0.5 - 0.5 * float(width)
    y = float(i // width) + 0.5 - 0.5 * float(width)
    r2 = 4.0 * (x * x + y * y) / float(width * width)
    if r2 >= 1.0:
        return
    d = wp.normalize(front + (right * x + down * y) * ((1.0 + warp_k * r2) / focal))
    t0 = float(0.0)
    t1 = float(140.0)
    if depth[i] > 0.0:
        t1 = depth[i] / wp.dot(d, front)
    for a in range(3):
        if wp.abs(d[a]) > 1.0e-7:
            p = (low[a] - eye[a]) / d[a]
            q = (-low[a] - eye[a]) / d[a]
            t0 = wp.max(t0, wp.min(p, q))
            t1 = wp.min(t1, wp.max(p, q))
        elif wp.abs(eye[a]) > -low[a]:
            return
    if t1 <= t0:
        return
    n = int(wp.ceil((t1 - t0) / step))
    ds = (t1 - t0) / float(n)
    path = float(0.0)
    whole = float(0.0)
    light = wp.vec3(0.0)
    end = wp.vec3(
        float(dust.shape[0] - 2), float(dust.shape[1] - 2), float(dust.shape[2] - 2)
    )
    for s in range(n):
        t = t0 + (float(s) + 0.5) * ds
        at = (eye + d * t - low) / h + wp.vec3(0.5)
        # Extend the last physical centre to the wall. Ghost cells contain
        # boundary conditions and cannot contribute to a camera ray.
        g = wp.min(end, wp.max(at, wp.vec3(1.0)))
        grey = veil._at(dust, g) * ds
        warm = veil._at(fat, g) * ds
        red = veil._at(blood, g) * ds
        both = grey + warm
        if both > 0.0 or red > 0.0:
            lamp = wp.clamp(600.0 / (t * t), 0.50, 1.32)
            body = (pale * grey + ochre * warm) * (0.45 + 0.55 * wp.exp(-path))
            for c in range(3):
                own = stain[c] * red
                seen = wp.exp(-path - stain[c] * whole) * (1.0 - wp.exp(-both - own))
                light[c] += lamp * seen * (body[c] + deep[c] * own) / (both + own)
            path += both
            whole += red
    tau[i] = path
    length[i] = whole
    scatter[i] = light


def look(source, snap, depth, f, blood):
    if blood is not None and blood.shape != f.box.shape:
        raise ValueError("Unexpected blood grid for the window")
    with wp.ScopedDevice(f.device):
        dust, fat = _haze(source, snap, f)
        red = wp.zeros_like(dust) if blood is None else wp.array(blood, dtype=float)
        light = wp.zeros(SIZE * SIZE, dtype=wp.vec3)
        tau, length = (wp.zeros(SIZE * SIZE, dtype=float) for _ in range(2))
        wp.launch(
            _portrait,
            SIZE * SIZE,
            inputs=[
                wp.vec3(*(CAM.origin - TOP)),
                *(wp.vec3(*a) for a in CAM.axes),
                float(FOCAL),
                K,
                SIZE,
                f.origin,
                f.box.pitch,
                min(veil.STEP_MM, f.box.pitch),
                dust,
                fat,
                red,
                wp.array(depth.ravel(), dtype=float),
                wp.vec3(*veil.PALE),
                wp.vec3(*veil.OCHRE),
                wp.vec3(*veil.STAIN),
                wp.vec3(*veil.DEEP),
                tau,
                length,
                light,
            ],
            record_tape=False,
        )
        return (
            tau.numpy().reshape(SIZE, SIZE),
            length.numpy().reshape(SIZE, SIZE),
            light.numpy().reshape(SIZE, SIZE, 3),
        )


def submerged(scope, parts, tip, rpm, b, snap, paint):
    scene = combine(parts)
    rgb, depth, tags = scope.render(
        scene, tip, math.tau * (b.time_s * rpm / 60 % 1), min(1.0, rpm / 20000)
    )
    rgb = paint(rgb, tags, scene, scope.device)
    rgb[tags == CANNULA] *= np.array([0.80, 1.02, 1.12], np.float32)
    solid = (wet(snap, b.fluid.box) | (snap.status == DEPOSITED)) & (
        b.source.diameter_mm[snap.ids] >= veil.FINE_MM
    )
    out, depth = veil.grains(
        b.source,
        snap.ids[solid],
        snap.xyz[solid],
        snap.status[solid],
        rgb,
        depth,
        b.time_s,
        scope.device,
    )
    tau, length, light = look(b.source, snap, depth, b.fluid, snap.blood)
    out = (
        out * np.exp(-tau[..., None] - length[..., None] * np.array(veil.STAIN)) + light
    )
    out[~APERTURE] = 0.0
    return out.astype(np.float32)


class WindowEye(Eye):
    """Identical dry geometry, moving surface and deep fluid at the same time."""

    def full(self, snap=None):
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
        return develop(submerged(scope, parts, tip, rpm, b, snap, paint))
