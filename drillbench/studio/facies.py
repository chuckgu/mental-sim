"""Cut bone and a turning burr in the endoscope picture. Display only.

The cutting model holds a homogeneous mixture in each layer. A person expects
a net of struts around marrow. This module draws one: the share of bone is
that of the cutting model and the struts have its thickness, but their course
is a fixed random foam. Colours, relief and gloss are assumptions. No force,
particle, flow or visibility result depends on anything here.
"""

from functools import lru_cache

import numpy as np

from ..engine import wp
from ..scope.optics import CAM, FOCAL, K, SIZE
from ..spine.export import b64
from .cloud import DEPOSITED, MINERAL
from .lamina import TOP
from .population import Population
from .veil import _at, _splat

# No gradients are needed here. Without them, and with loops kept as loops, the
# first picture after an installation waits seconds for its kernel, not a minute.
wp.set_module_options({"enable_backward": False, "max_unroll": 0})

BONE = (23, 25, 26)  # dense, transition, spongy
FLAVUM, DURA, MUSCLE = 45, 46, 47  # below and around the lamina
TURNING = 91
STRUT_MM = Population().law.thickness_mm
PITCH_MM = 1.34  # of the foam cells, so that struts and plates fill 24 % of a cut
PLATES = 0.26  # share of the walls between two cells that are filled
THIN_MM, THIN_PITCH_MM = 0.50 * STRUT_MM, 0.86  # cross struts between the main ones
JITTER = 0.92
COUNT, CELL = 83, 0.2  # display lattice for settled powder
LOW = -0.5 * COUNT * CELL
LAMPS = 12
VOXEL_MM, NEAR_MM, FAR_MM = 0.1, -0.15, 0.36  # lattice sent to the browser
POWDER = wp.vec3(0.90, 0.865, 0.79)


@wp.func
def _ramp(a: float, b: float, x: float):
    t = wp.clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.func
def _node(c: wp.vec3i, seed: int):
    """One jittered point per lattice cell, with a value used for its walls."""
    r = wp.rand_init(seed, c[0] * 7919 + c[1] * 104729 + c[2] * 1299709)
    return wp.vec4(
        float(c[0]) + 0.5 + JITTER * (wp.randf(r) - 0.5),
        float(c[1]) + 0.5 + JITTER * (wp.randf(r) - 0.5),
        float(c[2]) + 0.5 + JITTER * (wp.randf(r) - 0.5),
        wp.randf(r),
    )


@wp.func
def _foam(p: wp.vec3, pitch: float, half: float, plates: float, seed: int):
    """Distance in mm to the nearest strut of one foam, negative inside one.

    Struts run along the edges, where three cells meet. Some of the walls
    between two cells are filled, as plates in bone are.
    """
    q = p / pitch
    b = wp.vec3i(int(wp.floor(q[0])), int(wp.floor(q[1])), int(wp.floor(q[2])))
    f1 = float(1.0e6)
    f2 = float(1.0e6)
    f3 = float(1.0e6)
    s1 = wp.vec4(0.0)
    s2 = wp.vec4(0.0)
    s3 = wp.vec4(0.0)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                s = _node(b + wp.vec3i(x, y, z), seed)
                e = wp.vec3(s[0], s[1], s[2]) - q
                f = wp.dot(e, e)
                if f < f1:
                    f3 = f2
                    s3 = s2
                    f2 = f1
                    s2 = s1
                    f1 = f
                    s1 = s
                elif f < f2:
                    f3 = f2
                    s3 = s2
                    f2 = f
                    s2 = s
                elif f < f3:
                    f3 = f
                    s3 = s
    u = wp.vec3(s2[0] - s1[0], s2[1] - s1[1], s2[2] - s1[2])
    v = wp.vec3(s3[0] - s1[0], s3[1] - s1[1], s3[2] - s1[2])
    lu = wp.length(u)
    lv = wp.length(v)
    # Distances to the two walls, then to the line in which they meet.
    a = 0.5 * (f2 - f1) / lu
    c = 0.5 * (f3 - f1) / lv
    k = wp.dot(u, v) / (lu * lv)
    line = wp.max(0.0, a * a + c * c - 2.0 * a * c * k) / wp.max(0.02, 1.0 - k * k)
    gap = wp.sqrt(line) * pitch - half
    pair = s1[3] + s2[3]
    if pair - wp.floor(pair) < plates:
        gap = wp.min(gap, a * pitch - 0.77 * half)
    return gap


@wp.func
def _gap(p: wp.vec3):
    """Distance in mm to the nearest strut: main ones, and thin ones in places."""
    seed = wp.rand_init(911)
    q = p + 0.20 * wp.vec3(
        wp.noise(seed, p * 0.9),
        wp.noise(seed, p * 0.9 + wp.vec3(31.0, 0.0, 0.0)),
        wp.noise(seed, p * 0.9 + wp.vec3(0.0, 47.0, 0.0)),
    )
    wide = 1.0 + 0.55 * wp.noise(seed, p * 1.1)
    main = _foam(q, PITCH_MM, 0.54 * STRUT_MM * wide, PLATES, 4211)
    some = 0.25 * _ramp(0.0, 0.25, wp.noise(seed, p * 0.7))
    if some < 0.25:
        thin = _foam(q, THIN_PITCH_MM, 0.5 * THIN_MM * wide, 0.0, 977)
        main = wp.min(main, some + thin)
    return main


@wp.kernel
def _probe(p: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float)):
    i = wp.tid()
    gap[i] = _gap(p[i])


def struts(points, device=None):
    """Drawn distance to a strut at points given in mm from the bone surface."""
    p = wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device=device)
    out = wp.zeros(len(p), dtype=float, device=device)
    wp.launch(_probe, dim=len(p), inputs=[p, out], device=device)
    return out.numpy()


@lru_cache(maxsize=4)
def lattice(lamina, low, high):
    """The same net for the 3-D view of a block that spans low to high, in mm.

    Distances vary smoothly, so a coarse lattice still gives sharp struts.
    """
    ends = np.array([low, high], float)
    ends[:, 2] = TOP[2] - np.array([lamina.thickness - lamina.shell, lamina.shell])
    n = np.ceil((ends[1] - ends[0]) / VOXEL_MM).astype(int) + 1
    z, y, x = np.indices(n[::-1]).reshape(3, -1) * VOXEL_MM
    gap = struts(np.stack([x, y, z], axis=1) + ends[0] - TOP)
    level = np.clip((gap - NEAR_MM) / (FAR_MM - NEAR_MM), 0.0, 1.0)
    return dict(
        shape=n.tolist(),
        origin_mm=ends[0].tolist(),
        step_mm=VOXEL_MM,
        range_mm=[NEAR_MM, FAR_MM],
        layers_mm=[TOP[2], lamina.thickness, lamina.shell, lamina.transition],
        gaps=b64(np.rint(255 * level), "u1"),
    )


@wp.func
def _edge(p: wp.vec3, seed: wp.uint32):
    return _gap(p) + 0.05 * wp.noise(seed, p * 6.0)


@wp.func
def _relief(p: wp.vec3, gap: float, seed: wp.uint32):
    """Height in mm of milled spongy bone. The burr leaves flat strut ends, the
    water takes marrow out of the gaps, and both stay rough."""
    fine = 0.6 * wp.noise(seed, p * 9.0) + 0.4 * wp.noise(seed, p * 21.0)
    return 0.026 * fine - 0.17 * _ramp(-0.02, 0.17, gap)


@wp.func
def _spin(n: wp.vec3, d: wp.vec3, axis: wp.vec3, radius: float, seed: wp.uint32):
    """One exposure spans many turns. What is left of the flutes are fine rings
    and a highlight drawn out around the axis."""
    a = wp.dot(n, axis)
    facing = wp.max(0.0, -wp.dot(n, d))
    ring = 0.6 * wp.noise(seed, wp.vec3(a * radius * 9.0, 0.5, 0.5))
    ring += 0.4 * wp.noise(seed, wp.vec3(a * radius * 27.0, 3.5, 0.5))
    polar = wp.acos(wp.clamp(a, -1.0, 1.0)) - wp.acos(
        wp.clamp(-wp.dot(d, axis), -1.0, 1.0)
    )
    band = wp.exp(-polar * polar / 0.035) * wp.pow(facing, 3.0)
    light = (0.27 + 0.62 * facing) * (1.0 + 0.24 * ring)
    steel = wp.vec3(0.61, 0.585, 0.54) * light
    return steel + wp.vec3(1.0, 0.985, 0.95) * (0.52 * band * (1.0 + 0.6 * ring))


@wp.func
def _dusted(
    s: wp.vec3, dust: wp.array3d(dtype=float), low: float, h: float, seed: wp.uint32
):
    """Share of the surface under settled powder."""
    area = _at(dust, (s - wp.vec3(low)) / h - wp.vec3(0.5)) * h / 0.75
    if area <= 1.0e-4:
        return 0.0
    speck = 0.5 + 0.62 * wp.noise(seed, s * 13.0) + 0.30 * wp.noise(seed, s * 29.0)
    return _ramp(speck - 0.33, speck + 0.33, 1.0 - wp.exp(-area))


@wp.func
def _lit(
    mesh: wp.uint64,
    eye: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    p: wp.vec3,
    d: wp.vec3,
    n: wp.vec3,
    colour: wp.vec3,
    wet: float,
    i: int,
):
    """A ring of lamps around the lens, with cast shadows."""
    diffuse = float(0.0)
    gloss = float(0.0)
    turn = wp.randf(wp.rand_init(3, i)) * 6.2831853 / float(LAMPS)
    for j in range(LAMPS):
        a = 6.2831853 * float(j) / float(LAMPS) + turn
        lamp = eye - p + right * (2.6 * wp.cos(a)) + down * (2.6 * wp.sin(a))
        way = wp.normalize(lamp)
        block = wp.mesh_query_ray(mesh, p - 0.018 * d, way, wp.length(lamp))
        if not block.result:
            diffuse += wp.max(0.0, wp.dot(n, way))
            half = wp.normalize(way - d)
            gloss += wp.pow(wp.max(0.0, wp.dot(half, n)), 48.0)
    z = wp.dot(p - eye, front)
    # Light reaches steep walls after a first bounce on bone, so it is warm.
    light = wp.vec3(0.80 * diffuse / float(LAMPS)) + wp.vec3(0.37, 0.325, 0.265)
    light *= wp.clamp(600.0 / (z * z), 0.50, 1.32)
    return wp.cw_mul(colour, light) + wp.vec3(1.0, 0.99, 0.96) * (
        1.5 * wet * gloss / float(LAMPS)
    )


@wp.func
def _ligament(s: wp.vec3, seed: wp.uint32):
    """Yellow elastic tissue. Its fibres run from one lamina to the next."""
    fibre = 0.6 * wp.noise(seed, wp.cw_mul(s, wp.vec3(6.5, 0.55, 6.5)))
    fibre += 0.4 * wp.noise(seed, wp.cw_mul(s, wp.vec3(17.0, 1.1, 17.0)))
    patch = wp.noise(seed, s * 0.55 + wp.vec3(0.0, 0.0, 23.0))
    colour = wp.vec3(1.08, 0.89, 0.43) + wp.vec3(0.04, 0.07, 0.12) * patch
    return colour * (1.0 + 0.26 * fibre)


@wp.func
def _membrane(s: wp.vec3, seed: wp.uint32):
    """Pale, smooth and faintly blue, with thin vessels that run lengthwise."""
    band = wp.noise(seed, wp.cw_mul(s, wp.vec3(0.9, 0.16, 0.9)))
    colour = wp.vec3(0.80, 0.80, 0.84) * (1.0 + 0.10 * band)
    bend = s + 0.5 * wp.vec3(wp.noise(seed, s * 0.45), 0.0, 0.0)
    line = wp.noise(seed, wp.cw_mul(bend, wp.vec3(1.25, 0.24, 1.25)))
    vessel = 1.0 - _ramp(0.012, 0.045, wp.abs(line))
    colour -= wp.vec3(0.16, 0.50, 0.50) * vessel
    return colour


@wp.func
def _fleshy(s: wp.vec3, seed: wp.uint32):
    """Muscle bundles with paler sheaths and lobules of fat."""
    bend = s + 0.7 * wp.vec3(wp.noise(seed, s * 0.4), 0.0, 0.0)
    bundle = wp.noise(seed, wp.cw_mul(bend, wp.vec3(2.6, 0.5, 2.0)))
    fibre = wp.noise(seed, wp.cw_mul(bend, wp.vec3(12.0, 1.0, 9.0)))
    fat = _ramp(0.05, 0.42, wp.noise(seed, s * 0.62 + wp.vec3(5.0, 0.0, 3.0)))
    lobe = 1.0 + 0.16 * wp.noise(seed, s * 3.4)
    meat = wp.vec3(0.80, 0.43, 0.36) * (1.0 + 0.30 * bundle + 0.20 * fibre)
    sheath = _ramp(0.18, 0.46, bundle)
    meat = meat * (1.0 - 0.6 * sheath) + wp.vec3(0.95, 0.76, 0.68) * (0.6 * sheath)
    return meat * (1.0 - fat) + wp.vec3(1.0, 0.80, 0.50) * (lobe * fat)


@wp.kernel
def _paint(
    mesh: wp.uint64,
    indices: wp.array(dtype=int),
    normals: wp.array(dtype=wp.vec3),
    eye: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    focal: float,
    warp_k: float,
    width: int,
    kind: wp.array(dtype=int),
    top: wp.vec3,
    layers: wp.vec3,
    ball: wp.vec3,
    axis: wp.vec3,
    radius: float,
    dust: wp.array3d(dtype=float),
    low: float,
    h: float,
    rgb: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if kind[i] == 0:
        return
    x = float(i % width) + 0.5 - 0.5 * float(width)
    y = float(i // width) + 0.5 - 0.5 * float(width)
    r2 = 4.0 * (x * x + y * y) / float(width * width)
    d = wp.normalize(front + (right * x + down * y) * ((1.0 + warp_k * r2) / focal))
    hit = wp.mesh_query_ray(mesh, eye, d, 140.0)
    if not hit.result:
        return
    p = eye + d * hit.t
    seed = wp.rand_init(77)
    if kind[i] == 2:
        rgb[i] = _spin(wp.normalize(p - ball), d, axis, radius, seed)
        return

    q = hit.face * 3
    n = wp.normalize(
        normals[indices[q]] * hit.u
        + normals[indices[q + 1]] * hit.v
        + normals[indices[q + 2]] * (1.0 - hit.u - hit.v)
    )
    if wp.dot(n, d) > 0.0:
        n = -n
    s = p - top
    if kind[i] >= 3:
        soft = wp.vec3(0.0)
        bumpy = float(0.16)
        if kind[i] == 3:
            soft = _ligament(s, seed)
        elif kind[i] == 4:
            soft = _membrane(s, seed)
        else:
            soft = _fleshy(s, seed)
            bumpy = 0.55
        u = wp.noise(seed, s * 2.1)
        v = wp.noise(seed, s * 2.1 + wp.vec3(0.0, 0.0, 9.0))
        n = wp.normalize(n + bumpy * wp.vec3(u, v, 0.0))
        moist = float(0.30)
        cover = _dusted(s, dust, low, h, seed)
        soft = soft * (1.0 - cover) + POWDER * cover
        moist *= 1.0 - 0.85 * cover
        rgb[i] = _lit(mesh, eye, right, down, front, p, d, n, soft, moist, i)
        return

    # The model changes layers at flat depths. Drawn, the border wanders by
    # about 0.1 mm inside the transition.
    depth = wp.min(-s[2], layers[0] + s[2])
    depth += 0.10 * wp.noise(seed, s * 0.9) + 0.05 * wp.noise(seed, s * 2.6)
    spongy = _ramp(layers[1], layers[1] + layers[2], depth)

    # Dense bone is ivory. Where it was cut it has faint marks along the feed,
    # and the outer face keeps a pink film and the mouths of small vessels.
    cut = _ramp(0.02, 0.14, -s[2])
    tone = wp.noise(seed, s * 0.42)
    marks = cut * wp.noise(seed, wp.cw_mul(s, wp.vec3(7.0, 0.9, 7.0)))
    colour = wp.vec3(0.93, 0.84, 0.70) + wp.vec3(0.015, 0.045, 0.085) * tone
    colour *= 1.0 + 0.06 * wp.noise(seed, s * 1.9) + 0.05 * marks
    film = _ramp(-0.25, 0.55, wp.noise(seed, s * 0.33 + wp.vec3(0.0, 17.0, 0.0)))
    film *= (1.0 - cut) * (0.75 + 0.5 * wp.noise(seed, s * 2.7))
    colour -= wp.vec3(0.01, 0.07, 0.07) * film
    pore = _ramp(0.56, 0.72, wp.noise(seed, s * 2.3 + wp.vec3(5.0, 0.0, 0.0)))
    colour -= wp.vec3(0.30, 0.46, 0.42) * pore
    wet = 0.16 + 0.10 * (1.0 - cut)
    if spongy > 0.0:
        gap = _edge(s, seed)
        # The burr smears bone paste and torn fibres from the struts over the
        # marrow, which stays open in the middle of the gaps.
        strut = 1.0 - _ramp(-0.02, 0.11, gap)
        torn = 0.6 * wp.noise(seed, s * 2.3) + 0.4 * wp.noise(seed, s * 6.7)
        paste = 1.0 - _ramp(0.02, 0.20, gap - 0.34 * torn)
        paste *= 0.66 + 0.40 * wp.noise(seed, s * 15.0)
        fat = _ramp(-0.35, 0.45, wp.noise(seed, s * 0.7 + wp.vec3(9.0, 0.0, 0.0)))
        marrow = wp.vec3(0.95, 0.40, 0.25) * (1.0 - fat)
        marrow += wp.vec3(1.02, 0.66, 0.34) * fat
        marrow *= 1.0 + 0.24 * wp.noise(seed, s * 4.3) + 0.12 * wp.noise(seed, s * 11.0)
        marrow *= 1.0 - 0.34 * wp.exp(-wp.max(0.0, gap) / 0.07)
        bone = wp.vec3(1.12, 0.99, 0.83) * (1.0 + 0.10 * wp.noise(seed, s * 7.0))
        mixed = marrow * (1.0 - paste) + wp.vec3(1.08, 0.88, 0.77) * paste
        mixed = mixed * (1.0 - strut) + bone * strut
        colour = colour * (1.0 - spongy) + mixed * spongy
        wet += (0.34 - 0.32 * wp.max(strut, paste)) * spongy
        e = 0.03
        here = _relief(s, gap, seed)
        slope = wp.vec3(0.0)
        for j in range(3):
            near = s
            near[j] += e
            slope[j] = (_relief(near, _edge(near, seed), seed) - here) / e
        n = wp.normalize(n - 0.8 * spongy * (slope - n * wp.dot(slope, n)))
    else:
        rough = 0.05 * wp.vec3(marks, tone, marks)
        u = wp.noise(seed, s * 1.7)
        v = wp.noise(seed, s * 1.7 + wp.vec3(0.0, 0.0, 9.0))
        n = wp.normalize(n + rough + 0.07 * (1.0 - cut) * wp.vec3(u, v, 0.0))

    # Powder that settled here, by its projected area on the surface.
    cover = _dusted(s, dust, low, h, seed)
    colour = colour * (1.0 - cover) + POWDER * cover
    wet *= 1.0 - 0.85 * cover

    rgb[i] = _lit(mesh, eye, right, down, front, p, d, n, colour, wet, i)


def powder(source, snap, device):
    """Projected area of settled mineral per volume, mm2/mm3."""
    here = snap.status == DEPOSITED
    here &= source.phase[snap.ids] == MINERAL
    ids = snap.ids[here]
    area = 1.5 * source.volume_mm3[ids] / source.diameter_mm[ids]
    with wp.ScopedDevice(device):
        dust, unused = (wp.zeros((COUNT,) * 3, dtype=float) for _ in range(2))
        if len(ids):
            wp.launch(
                _splat,
                dim=len(ids),
                inputs=[
                    wp.array(snap.xyz[here], dtype=wp.vec3),
                    wp.array(area / CELL**3, dtype=float),
                    wp.ones(len(ids), dtype=int),
                    LOW,
                    CELL,
                    dust,
                    unused,
                ],
                record_tape=False,
            )
    return dust


def dress(rgb, tags, buffers, device, *, tip, axis, radius, lamina, turning, dust=None):
    """Repaint bone, and the burr while it turns, in a first-hit picture.

    `buffers` is the scene that was rendered. Other pixels stay as they are.
    """
    v, f, n, _ = buffers
    kind = np.isin(tags, BONE).astype(np.int32)
    for code, tag in enumerate((FLAVUM, DURA, MUSCLE), 3):
        kind[tags == tag] = code
    if turning:
        kind[tags == TURNING] = 2
    with wp.ScopedDevice(device):
        tri = wp.array(f.ravel(), dtype=int)
        mesh = wp.Mesh(points=wp.array(v, dtype=wp.vec3), indices=tri)
        out = wp.array(rgb.reshape(-1, 3), dtype=wp.vec3)
        if dust is None:
            dust = wp.zeros((COUNT,) * 3, dtype=float)
        wp.launch(
            _paint,
            dim=SIZE * SIZE,
            inputs=[
                mesh.id,
                tri,
                wp.array(n, dtype=wp.vec3),
                wp.vec3(*CAM.origin),
                *(wp.vec3(*a) for a in CAM.axes),
                float(FOCAL),
                K,
                SIZE,
                wp.array(kind.ravel(), dtype=int),
                wp.vec3(*TOP),
                wp.vec3(lamina.thickness, lamina.shell, lamina.transition),
                wp.vec3(*map(float, tip)),
                wp.vec3(*map(float, axis)),
                float(radius),
                dust,
                LOW,
                CELL,
                out,
            ],
            record_tape=False,
        )
        return out.numpy().reshape(SIZE, SIZE, 3).copy()
