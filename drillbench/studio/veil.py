"""Endoscope picture of the material in the water. Display only.

Every reported number comes from `visibility.Aperture`. This module draws the
same packets for a person: fines become haze that ends at the rendered surface
of each pixel, and larger grains and marrow drops appear one by one at their
true size and expected number. Blood stains what lies behind it with the
absorption used by the meter. Colours and the lamp falloff are assumptions.
"""

import numpy as np
from scipy.ndimage import map_coordinates

from ..engine import wp
from ..scope.optics import APERTURE, CAM, FOCAL, K, SIZE, project
from ..spine.export import b64
from .blood_optics import ABSORPTION_MM, REDUCED_MM
from .cloud import DEPOSITED, MINERAL, SUSPENDED
from .lamina import TOP
from .turbidity import QEXT
from .visibility import ROOF_MM

FINE_MM = 0.09  # below this a single particle is smaller than a pixel
COUNT, CELL = 49, 1.0 / 3.0  # display lattice over the liquid chamber
LOW = -0.5 * COUNT * CELL
STEP_MM = 0.2
WHOLE = 2.0**32  # parts of one unit of density. Sums of whole numbers repeat.
PALE = (0.83, 0.80, 0.72)
OCHRE = (0.77, 0.46, 0.19)
STAIN = tuple(a + REDUCED_MM for a in ABSORPTION_MM)  # RGB, per mm of whole blood
DEEP = (0.46, 0.055, 0.045)  # whole blood too thick to see through
FULL_PER_MM = 4.0  # densest haze that the 3-D view can show
NOTHING = 2**63 - 1
BASE = 2**24


def below_roof(xyz, top=8.0):
    """The lens is under water. Fat that floats against the lid is behind it."""
    return xyz[:, 2] <= top - ROOF_MM


@wp.kernel
def _splat(
    position: wp.array(dtype=wp.vec3),
    density: wp.array(dtype=float),
    mineral: wp.array(dtype=int),
    low: float,
    h: float,
    dust: wp.array3d(dtype=wp.int64),
    fat: wp.array3d(dtype=wp.int64),
):
    # Quadratic B-spline. Shares beyond a wall fold back, so area is kept.
    i = wp.tid()
    g = (position[i] - wp.vec3(low)) / h - wp.vec3(0.5)
    b = wp.vec3i(
        int(wp.floor(g[0] + 0.5)), int(wp.floor(g[1] + 0.5)), int(wp.floor(g[2] + 0.5))
    )
    end = dust.shape[0] - 1
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                q = b + wp.vec3i(x, y, z)
                w = density[i]
                for m in range(3):
                    r = wp.abs(g[m] - float(q[m]))
                    if r < 0.5:
                        w *= 0.75 - r * r
                    else:
                        w *= 0.5 * (1.5 - r) * (1.5 - r)
                    q[m] = wp.clamp(q[m], 0, end)
                part = wp.int64(wp.round(wp.float64(w) * wp.float64(WHOLE)))
                if mineral[i] == 1:
                    wp.atomic_add(dust, q[0], q[1], q[2], part)
                else:
                    wp.atomic_add(fat, q[0], q[1], q[2], part)


@wp.kernel
def _level(parts: wp.array3d(dtype=wp.int64), field: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    field[i, j, k] = float(wp.float64(parts[i, j, k]) / wp.float64(WHOLE))


def splat(xyz, density, mineral, count, h):
    """Density of mineral and of the rest on a lattice of `count` cells a side.

    The device adds in any order. Decimals would then end in other digits on
    every run, and a picture of the same state would not repeat.
    """
    shape = (count,) * 3
    parts = [wp.zeros(shape, dtype=wp.int64) for _ in range(2)]
    fields = [wp.zeros(shape, dtype=float) for _ in range(2)]
    if len(xyz):
        inputs = [
            wp.array(xyz, dtype=wp.vec3),
            wp.array(density, dtype=float),
            wp.array(mineral, dtype=int),
            -0.5 * count * h,
            h,
            *parts,
        ]
        wp.launch(_splat, len(xyz), inputs=inputs, record_tape=False)
        for a, b in zip(parts, fields, strict=True):
            wp.launch(_level, shape, inputs=[a, b], record_tape=False)
    return fields


@wp.func
def _at(field: wp.array3d(dtype=float), g: wp.vec3):
    n = wp.vec3i(field.shape[0], field.shape[1], field.shape[2])
    b = wp.vec3i(int(wp.floor(g[0])), int(wp.floor(g[1])), int(wp.floor(g[2])))
    u = g - wp.vec3(float(b[0]), float(b[1]), float(b[2]))
    total = float(0.0)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                i = b[0] + x
                j = b[1] + y
                k = b[2] + z
                if wp.min(wp.min(i, j), k) >= 0 and i < n[0] and j < n[1] and k < n[2]:
                    w = wp.where(x == 1, u[0], 1.0 - u[0])
                    w *= wp.where(y == 1, u[1], 1.0 - u[1])
                    w *= wp.where(z == 1, u[2], 1.0 - u[2])
                    total += w * field[i, j, k]
    return total


@wp.kernel
def _march(
    eye: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    focal: float,
    warp_k: float,
    width: int,
    low: float,
    h: float,
    step: float,
    dust: wp.array3d(dtype=float),
    fat: wp.array3d(dtype=float),
    blood: wp.array3d(dtype=float),
    corner: wp.vec3,
    pitch: float,
    depth: wp.array(dtype=float),
    pale: wp.vec3,
    ochre: wp.vec3,
    stain: wp.vec3,
    deep: wp.vec3,
    scatter: wp.array(dtype=wp.vec3),
    tau: wp.array(dtype=float),
    length: wp.array(dtype=float),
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
            p = (low - eye[a]) / d[a]
            q = (-low - eye[a]) / d[a]
            t0 = wp.max(t0, wp.min(p, q))
            t1 = wp.min(t1, wp.max(p, q))
    if t1 <= t0:
        return
    n = int(wp.ceil((t1 - t0) / step))
    ds = (t1 - t0) / float(n)
    path = float(0.0)
    whole = float(0.0)
    light = wp.vec3(0.0)
    for s in range(n):
        t = t0 + (float(s) + 0.5) * ds
        at = eye + d * t
        g = (at - wp.vec3(low)) / h - wp.vec3(0.5)
        grey = _at(dust, g) * ds
        warm = _at(fat, g) * ds
        red = _at(blood, (at - corner) / pitch) * ds
        both = grey + warm
        if both > 0.0 or red > 0.0:
            # The lamp is at the lens. Haze close to it is bright and haze
            # behind other haze receives less light. Single scattering only.
            lamp = wp.clamp(600.0 / (t * t), 0.50, 1.32)
            body = (pale * grey + ochre * warm) * (0.45 + 0.55 * wp.exp(-path))
            for c in range(3):
                own = stain[c] * red
                seen = wp.exp(-path - stain[c] * whole) * (1.0 - wp.exp(-both - own))
                light[c] += lamp * seen * (body[c] + deep[c] * own) / (both + own)
            path += both
            whole += red
    scatter[i] = light
    tau[i] = path
    length[i] = whole


def _spread(source, ids, xyz):
    """Extinction per mm of mineral and of fat on the display lattice."""
    mineral = source.phase[ids] == MINERAL
    area = np.where(mineral, *QEXT) * 1.5
    area = area * source.volume_mm3[ids] / source.diameter_mm[ids]
    return splat(xyz, area / CELL**3, mineral, COUNT, CELL)


def volume(source, snap, device):
    """What hangs in the water, for the 3-D view: extinction of all particles
    per mm and volume fraction of blood, on one lattice around the block.

    Eight bits hold the square root, which keeps thin haze next to a plume.
    """
    wet = (snap.status == SUSPENDED) & below_roof(snap.xyz)
    with wp.ScopedDevice(device):
        grey = sum(f.numpy() for f in _spread(source, snap.ids[wet], snap.xyz[wet]))
    blood = getattr(snap, "blood", None)
    red = np.zeros_like(grey)
    if blood is not None:
        corner = -0.5 * snap.pitch_mm * (np.array(blood.shape) - 1)
        at = LOW + (np.indices(grey.shape) + 0.5) * CELL
        at = (at - corner[:, None, None, None]) / snap.pitch_mm
        red = map_coordinates(blood, at, order=1, mode="nearest")
    level = np.stack([grey / FULL_PER_MM, red], axis=-1)
    level = np.sqrt(np.clip(level, 0.0, 1.0)).transpose(2, 1, 0, 3)
    return dict(
        shape=[COUNT] * 3,
        low_mm=(TOP + LOW).tolist(),
        step_mm=CELL,
        full_per_mm=[FULL_PER_MM, float(np.mean(STAIN))],
        levels=b64(np.rint(255 * level), "u1"),
    )


def look(source, ids, xyz, depth, device, blood=None, pitch=CELL):
    """Each pixel up to its own surface: optical depth of the particles, length
    of whole blood in mm, and the light both send back."""
    if blood is None:
        blood = np.zeros((1, 1, 1))
    corner = -0.5 * pitch * (np.array(blood.shape) - 1)  # centre of the first cell
    with wp.ScopedDevice(device):
        dust, fat = _spread(source, ids, xyz)
        light = wp.zeros(SIZE * SIZE, dtype=wp.vec3)
        tau, length = (wp.zeros(SIZE * SIZE, dtype=float) for _ in range(2))
        wp.launch(
            _march,
            SIZE * SIZE,
            inputs=[
                wp.vec3(*(CAM.origin - TOP)),
                *(wp.vec3(*a) for a in CAM.axes),
                float(FOCAL),
                K,
                SIZE,
                LOW,
                CELL,
                STEP_MM,
                dust,
                fat,
                wp.array(blood, dtype=float),
                wp.vec3(*corner),
                float(pitch),
                wp.array(depth.ravel(), dtype=float),
                wp.vec3(*PALE),
                wp.vec3(*OCHRE),
                wp.vec3(*STAIN),
                wp.vec3(*DEEP),
                light,
                tau,
                length,
            ],
            record_tape=False,
        )
        flat = (tau.numpy(), length.numpy())
        return *(a.reshape(SIZE, SIZE) for a in flat), light.numpy().reshape(
            SIZE, SIZE, 3
        )


def haze(source, ids, xyz, depth, device):
    """Optical depth and scattered light of the particles alone."""
    tau, _, light = look(source, ids, xyz, depth, device)
    return tau, light


def _chance(ids, k):
    """A random number that belongs to a packet and never changes with time."""
    with np.errstate(over="ignore"):
        x = ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x = x + np.uint64(k * 0xD1B54A32D192ED03 % 2**64)
        x ^= x >> np.uint64(31)
        x = x * np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
    return (x >> np.uint64(11)).astype(float) / 2.0**53


def pieces(source, ids, xyz, status, time_s):
    """Whole grains held by weighted packets.

    A packet with 0.3 grains shows one in three out of ten packets and keeps
    that choice for the whole replay. The expected volume on screen is exact.
    """
    d = source.diameter_mm[ids]
    share = source.volume_mm3[ids] / (np.pi / 6.0 * d**3)
    count = np.floor(share + _chance(ids, 1)).astype(int)
    row = np.repeat(np.arange(len(ids)), count)
    turn = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    name = ids[row].astype(np.int64) * 64 + turn
    seeds = np.stack([_chance(name, k) for k in range(2, 8)], axis=1)
    d, still = d[row], status[row] == DEPOSITED
    mineral = source.phase[ids[row]] == MINERAL
    at = xyz[row].astype(float)
    # Several drops of one packet share its place. Give them its own width.
    loose = ((turn > 0) | ~mineral) & ~still
    at += np.where(loose[:, None], (seeds[:, :3] - 0.5) * 0.5, 0.0)
    at[still, 2] += 0.35 * d[still]
    angle = np.pi * seeds[:, 0]
    angle += np.where(still, 0.0, 12.0 * np.pi * (seeds[:, 4] - 0.5) * time_s)
    return at + TOP, d, mineral, angle, ids[row].astype(np.int32)


@wp.func
def _stone(a: float, b: float, seed: int):
    # Lowest of one top face and seven side faces: a small convex fragment.
    # Height first, then the two slopes of the face that is seen. The edges
    # below give the outline the mean area of the unit disc and a reach < 1.4.
    u = wp.rand_init(4171, seed)
    s = wp.randf(u, -0.45, 0.45)
    t = wp.randf(u, -0.45, 0.45)
    best = wp.vec3(0.46 + s * a + t * b, s, t)
    for k in range(7):
        turn = 0.897597901 * (float(k) + wp.randf(u, 0.25, 0.75))
        steep = wp.randf(u, 0.7, 2.6)
        edge = wp.randf(u, 0.80, 1.14)
        x = wp.cos(turn) * steep
        y = wp.sin(turn) * steep
        z = steep * edge - x * a - y * b
        if z < best[0]:
            best = wp.vec3(z, -x, -y)
    return best


@wp.kernel
def _stamp(
    uv: wp.array(dtype=wp.vec2),
    z: wp.array(dtype=float),
    axes: wp.array(dtype=wp.vec2),
    angle: wp.array(dtype=float),
    mineral: wp.array(dtype=int),
    seed: wp.array(dtype=int),
    width: int,
    nearest: wp.array(dtype=wp.int64),
):
    i = wp.tid()
    n = int(wp.ceil(1.45 * wp.max(axes[i][0], axes[i][1]))) + 1
    cx = int(wp.round(uv[i][0]))
    cy = int(wp.round(uv[i][1]))
    c = wp.cos(angle[i])
    s = wp.sin(angle[i])
    key = wp.int64(z[i] * 1.0e4) * wp.int64(BASE) + wp.int64(i)
    for y in range(wp.max(0, cy - n), wp.min(width, cy + n + 1)):
        for x in range(wp.max(0, cx - n), wp.min(width, cx + n + 1)):
            u = float(x) - uv[i][0]
            v = float(y) - uv[i][1]
            a = (u * c + v * s) / axes[i][0]
            b = (v * c - u * s) / axes[i][1]
            inside = a * a + b * b <= 1.0
            if mineral[i] == 1 and wp.min(axes[i][0], axes[i][1]) > 1.5:
                inside = _stone(a, b, seed[i])[0] > 0.0
            if inside:
                wp.atomic_min(nearest, y * width + x, key)


@wp.kernel
def _paint(
    uv: wp.array(dtype=wp.vec2),
    z: wp.array(dtype=float),
    axes: wp.array(dtype=wp.vec2),
    angle: wp.array(dtype=float),
    mineral: wp.array(dtype=int),
    seed: wp.array(dtype=int),
    width: int,
    nearest: wp.array(dtype=wp.int64),
    depth: wp.array(dtype=float),
    rgb: wp.array(dtype=wp.vec3),
):
    k = wp.tid()
    if nearest[k] == wp.int64(NOTHING):
        return
    i = int(nearest[k] % wp.int64(BASE))
    if depth[k] > 0.0 and z[i] > depth[k] + 0.15:
        return
    u = float(k % width) - uv[i][0]
    v = float(k // width) - uv[i][1]
    c = wp.cos(angle[i])
    s = wp.sin(angle[i])
    a = (u * c + v * s) / axes[i][0]
    b = (v * c - u * s) / axes[i][1]
    lamp = wp.clamp(600.0 / (z[i] * z[i]), 0.50, 1.32)
    if mineral[i] == 1:
        face = _stone(a, b, seed[i])
        nx = -(face[1] * c - face[2] * s)
        ny = -(face[1] * s + face[2] * c)
        normal = wp.normalize(wp.vec3(nx, ny, 1.0))
        # The lamps sit around the lens, so a face turned away is dim, not black.
        lit = 0.44 + 0.62 * wp.max(0.0, wp.dot(normal, wp.vec3(-0.34, -0.42, 0.84)))
        tone = wp.randf(wp.rand_init(97, seed[i]), 0.90, 1.04)
        rgb[k] = wp.vec3(0.94, 0.87, 0.75) * (lit * tone * lamp)
    else:
        # A fat drop is translucent: a yellow body and one small highlight.
        up = wp.sqrt(wp.max(0.04, 1.0 - a * a - b * b))
        x = (u + 0.3 * axes[i][0]) / axes[i][0]
        y = (v + 0.35 * axes[i][1]) / axes[i][1]
        spark = wp.pow(wp.max(0.0, 1.0 - x * x - y * y), 10.0)
        body = wp.vec3(0.92, 0.76, 0.44) * ((0.55 + 0.35 * up) * lamp)
        rgb[k] = (
            rgb[k] * 0.52 + body * 0.48 + wp.vec3(0.30, 0.28, 0.22) * (spark * lamp)
        )
    depth[k] = wp.where(depth[k] > 0.0, wp.min(z[i], depth[k]), z[i])


def grains(source, ids, xyz, status, rgb, depth, time_s, device):
    """Draw whole grains and drops at their own depth. Returns new arrays."""
    at, d, mineral, angle, seed = pieces(source, ids, xyz, status, time_s)
    if len(at) >= BASE:
        raise ValueError("Too many grains for one picture")
    if len(at):
        uv, z = project(at)
        keep = (z > 1.0) & (abs(uv - 0.5 * SIZE) < 0.6 * SIZE).all(axis=1)
        uv, z, d, mineral = uv[keep], z[keep], d[keep], mineral[keep]
        angle, seed = angle[keep], seed[keep]
    if not len(at) or not len(z):
        return rgb.copy(), depth.copy()
    radius = np.maximum(0.5 * FOCAL * d / z, 0.75)
    stretch = np.where(mineral, 1.12 + 0.36 * _chance(seed, 11), 1.0)
    axes = np.stack([radius * stretch, radius / stretch], axis=1)
    with wp.ScopedDevice(device):
        nearest = wp.full(SIZE * SIZE, NOTHING, dtype=wp.int64)
        shape = [
            wp.array(uv, dtype=wp.vec2),
            wp.array(z, dtype=float),
            wp.array(axes, dtype=wp.vec2),
            wp.array(angle, dtype=float),
            wp.array(mineral, dtype=int),
            wp.array(seed, dtype=int),
            SIZE,
            nearest,
        ]
        wp.launch(_stamp, len(z), inputs=shape, record_tape=False)
        colour = wp.array(rgb.reshape(-1, 3), dtype=wp.vec3)
        near = wp.array(depth.ravel(), dtype=float)
        wp.launch(_paint, SIZE * SIZE, inputs=[*shape, near, colour], record_tape=False)
        return (
            colour.numpy().reshape(SIZE, SIZE, 3).copy(),
            near.numpy().reshape(SIZE, SIZE).copy(),
        )


def underwater(source, snap, rgb, depth, time_s, device):
    """RGB of one replay frame seen through its suspended material and blood.

    Light passes the water twice. The picture is display-referred, with values
    near the square root of the light, so one pass gives what the eye sees and
    what the meter reports.
    """
    state = snap.status
    wet = (state == SUSPENDED) & below_roof(snap.xyz)
    fine = source.diameter_mm[snap.ids] < FINE_MM
    solid = (wet | (state == DEPOSITED)) & ~fine
    out, depth = grains(
        source,
        snap.ids[solid],
        snap.xyz[solid],
        state[solid],
        rgb,
        depth,
        time_s,
        device,
    )
    veiled = wet & fine
    tau, length, light = look(
        source,
        snap.ids[veiled],
        snap.xyz[veiled],
        depth,
        device,
        getattr(snap, "blood", None),
        getattr(snap, "pitch_mm", CELL),
    )
    out = out * np.exp(-tau[..., None] - length[..., None] * np.array(STAIN)) + light
    out[~APERTURE] = 0.0
    return out.astype(np.float32)
