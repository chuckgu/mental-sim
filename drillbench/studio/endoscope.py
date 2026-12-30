"""Endoscope picture lit the way an endoscope lights it. Display only.

Rays leave a lens of finite size. Light leaves a ring of fibres around it and
falls off with the square of the distance, so a tool near the lens is bright
and a deep groove is dark. Metal mirrors the scene, surfaces light each other
once, a turning burr is averaged over its turns, and suspended matter glows,
dims and blurs what lies behind it. Everything is linear light until the camera
response at the end. Materials are in finish.py. Every reported number still
comes from the modules that measure it, never from this picture.
"""

import math
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from ..engine import wp
from ..scope.optics import APERTURE, CAM, K, R2, SIZE
from ..transfer.scene import Camera, combine
from .cloud import DEPOSITED, MINERAL, SUSPENDED
from .facies import CELL, COUNT, LOW, _dusted
from .finish import (
    BURR,
    GRIT,
    Matter,
    _bone,
    _flesh,
    _floss,
    _ligament,
    _membrane,
    _metal,
    _noise,
    _plain,
    _powdered,
)
from .lamina import TOP
from .struts import piece
from . import veil

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

INNER_MM, OUTER_MM = 1.1, 2.1  # ring of fibres around the lens
LENS_MM = 0.03  # radius of the entrance pupil, for the blur of near things
# Bone powder of about 20 um scatters by 0.024 rad. A third of that remains when
# most of it hangs close to what is seen.
SPREAD = 0.008
RIM = 0.5  # brightness of the lamp at the edge of the view
EXPOSURE = 1.9
BEND = 1.094  # refractive index of fat over that of saline
FAT = wp.constant(wp.vec3(0.15, 0.35, 1.3))  # lost per mm of a drop
TALLOW = wp.constant(wp.vec3(0.62, 0.45, 0.16))  # light that a drop sends back
MILK = (0.74, 0.665, 0.52)  # colour of bone powder in the water
GAMMA, CHROMA, CRISP = 1.5, 0.16, 0.55  # response of the camera, assumptions


def near(distance_mm=8.5, field_deg=72.0):
    """A wide lens close to the bone, on the line of sight of the first camera."""
    target = np.array(CAM.target)
    # The angle of a Camera belongs to a picture 832 wide and 480 high.
    horizontal_deg = math.degrees(
        2.0 * math.atan(math.tan(math.radians(0.5 * field_deg)) * 832 / 480)
    )
    origin = target - distance_mm * CAM.axes[2]
    return Camera(tuple(origin), tuple(target), horizontal_deg)


def project(points, camera=CAM):
    """Pixel and depth of world points, as scope.optics does for its camera."""
    q = (np.asarray(points) - camera.origin) @ camera.axes.T
    z = q[:, 2]
    uv = q[:, :2] * (camera.focal * SIZE / 480) / np.maximum(1.0, z[:, None])
    r2 = (uv**2).sum(axis=1) / (SIZE * 0.5) ** 2
    m = np.ones_like(z)
    for _ in range(8 if camera is not CAM else 5):
        m = 1.0 / (1.0 + K * r2 * m * m)
    return uv * m[:, None] + (SIZE - 1) * 0.5, z


@wp.struct
class Stage:
    mesh: wp.uint64
    tri: wp.array(dtype=int)
    normal: wp.array(dtype=wp.vec3)
    tag: wp.array(dtype=int)
    burr: wp.uint64
    burr_tri: wp.array(dtype=int)
    burr_normal: wp.array(dtype=wp.vec3)
    head: int  # tag of the burr
    tip: wp.vec3
    x: wp.vec3
    y: wp.vec3
    axis: wp.vec3
    radius: float
    turning: int
    eye: wp.vec3
    right: wp.vec3
    down: wp.vec3
    front: wp.vec3
    focal: float
    warp_k: float
    work: float  # distance at which a white surface that faces the lamp is 1
    beam: float  # the lamp gives cos(angle)**beam
    width: int
    top: wp.vec3
    layers: wp.vec3
    place: wp.vec3
    swell: float
    flesh: int  # 1 if soft tissue surrounds the bone
    dust: wp.array3d(dtype=float)
    low: float
    h: float
    seed: wp.uint32


@wp.struct
class Hit:
    t: float
    n: wp.vec3
    tag: int


@wp.func
def _frac(x: float):
    return x - wp.floor(x)


@wp.func
def _inner(g: Stage, v: wp.vec3, turn: float):
    """A direction or an offset in the frame of the burr at one angle."""
    c = wp.cos(turn)
    s = wp.sin(turn)
    a = wp.dot(v, g.x)
    b = wp.dot(v, g.y)
    return wp.vec3(a * c + b * s, b * c - a * s, wp.dot(v, g.axis))


@wp.func
def _far(g: Stage, o: wp.vec3, d: wp.vec3):
    """Whether a ray passes the ball that the burr can reach."""
    m = o - g.tip
    b = wp.dot(m, d)
    return wp.dot(m, m) - b * b >= g.radius * g.radius or b >= g.radius


@wp.func
def _cast(g: Stage, o: wp.vec3, d: wp.vec3, far: float, turn: float):
    """First surface of the still scene or of the burr at one angle of its turn.

    Both meshes share one query in the code. A kernel compiles in a fraction
    of the time when the search through a mesh appears in it only once.
    """
    out = Hit()
    out.t = -1.0
    out.tag = 0
    best = far
    for k in range(2):
        mesh = g.mesh
        a = o
        b = d
        if k == 1:
            if _far(g, o, d):
                continue
            mesh = g.burr
            a = _inner(g, o - g.tip, turn)
            b = _inner(g, d, turn)
        r = wp.mesh_query_ray(mesh, a, b, best)
        if not r.result:
            continue
        best = r.t
        out.t = r.t
        q = 3 * r.face
        w = 1.0 - r.u - r.v
        if k == 0:
            out.tag = g.tag[r.face]
            out.n = (
                g.normal[g.tri[q]] * r.u
                + g.normal[g.tri[q + 1]] * r.v
                + g.normal[g.tri[q + 2]] * w
            )
        else:
            n = (
                g.burr_normal[g.burr_tri[q]] * r.u
                + g.burr_normal[g.burr_tri[q + 1]] * r.v
                + g.burr_normal[g.burr_tri[q + 2]] * w
            )
            c = wp.cos(turn)
            s = wp.sin(turn)
            out.tag = g.head
            out.n = (
                g.x * (n[0] * c - n[1] * s)
                + g.y * (n[0] * s + n[1] * c)
                + g.axis * n[2]
            )
    if out.t > 0.0:
        out.n = wp.normalize(out.n)
        if wp.dot(out.n, d) > 0.0:
            out.n = -out.n
    return out


@wp.func
def _open(g: Stage, o: wp.vec3, d: wp.vec3, far: float, turn: float):
    for k in range(2):
        mesh = g.mesh
        a = o
        b = d
        if k == 1:
            if _far(g, o, d):
                continue
            mesh = g.burr
            a = _inner(g, o - g.tip, turn)
            b = _inner(g, d, turn)
        if wp.mesh_query_ray_anyhit(mesh, a, b, far):
            return False
    return True


@wp.func
def _lamp(g: Stage, u: float, v: float):
    a = 6.2831853 * u
    low = INNER_MM * INNER_MM
    r = wp.sqrt(low + v * (OUTER_MM * OUTER_MM - low))
    return g.eye + g.right * (r * wp.cos(a)) + g.down * (r * wp.sin(a))


@wp.func
def _beam(g: Stage, p: wp.vec3, lamp: wp.vec3):
    way = p - lamp
    r2 = wp.dot(way, way)
    ahead = wp.max(0.0, wp.dot(way, g.front)) / wp.sqrt(r2)
    return g.work * g.work / wp.max(16.0, r2) * wp.pow(ahead, g.beam)


@wp.func
def _power(g: Stage, p: wp.vec3, lamp: wp.vec3, u: float):
    """Brightness of a white surface that faces this piece of the ring."""
    side = 1.0 + 0.5 * wp.cos(6.2831853 * u + 2.2)  # the bundle is not even
    return side * _beam(g, p, lamp)


@wp.func
def _matter(g: Stage, p: wp.vec3, h: Hit, turn: float):
    s = p - g.top
    if h.tag >= 90:
        at = p - g.tip
        spot = wp.vec3(0.0, 0.0, wp.dot(at, g.axis))
        axis = g.axis
        if h.tag == 96:
            spot = _inner(g, at, turn)
        if h.tag == 94:
            axis = wp.vec3(0.0, 0.0, 1.0)
        return _metal(spot, h.n, axis, h.tag)
    m = Matter()
    if h.tag == 47:
        m = _flesh(s, h.n)
    elif h.tag == 45:
        m = _ligament(s, h.n)
    elif h.tag == 46:
        m = _membrane(s, h.n)
    else:
        m = _bone(s, h.n, g.layers, g.place, g.swell, g.seed)
    m = _powdered(m, s, _dusted(s, g.dust, g.low, g.h, g.seed), h.n)
    m.along = m.rough
    side = wp.vec3(0.6, 0.64, 0.48) + 0.3 * m.n[0] * g.right
    m.grain = wp.normalize(wp.cross(m.n, side))
    return m


@wp.func
def _ggx(m: Matter, view: wp.vec3, way: wp.vec3):
    """Reflected share for a lamp of unit brightness, times the cosine."""
    half = wp.normalize(view + way)
    nh = wp.max(0.0, wp.dot(m.n, half))
    nv = wp.max(0.05, wp.dot(m.n, view))
    nl = wp.max(0.0, wp.dot(m.n, way))
    a = m.rough * m.rough
    b = m.along * m.along
    u = wp.dot(half, m.grain) / b
    v = wp.dot(half, wp.cross(m.n, m.grain)) / a
    q = u * u + v * v + nh * nh
    k = 0.5 * wp.sqrt(a * b)
    mask = nl / (nl * (1.0 - k) + k) / (nv * (1.0 - k) + k)
    rise = wp.pow(1.0 - wp.max(0.0, wp.dot(view, half)), 5.0)
    return (m.f0 + (wp.vec3(1.0) - m.f0) * rise) * (0.25 * mask / (a * b * q * q))


@wp.func
def _ray(g: Stage, x: float, y: float):
    r2 = 4.0 * (x * x + y * y) / float(g.width * g.width)
    return wp.normalize(
        g.front + (g.right * x + g.down * y) * ((1.0 + g.warp_k * r2) / g.focal)
    )


@wp.func
def _wisps(g: Stage, o: wp.vec3, d: wp.vec3, far: float, jitter: float):
    """Loose fibres before the surface: their light, and what they let through."""
    light = wp.vec3(0.0)
    through = float(1.0)
    s = o - g.top
    low = (1.55 - s[2]) / d[2]
    high = (-0.10 - s[2]) / d[2]
    t0 = wp.max(0.0, wp.min(low, high))
    t1 = wp.min(far, wp.max(low, high))
    if t1 <= t0:
        return wp.vec4(0.0, 0.0, 0.0, 1.0)
    ds = (t1 - t0) / 16.0
    for j in range(16):
        q = s + d * (t0 + (float(j) + jitter) * ds)
        thick = _floss(q) * ds
        if thick > 1.0e-3:
            part = through * (1.0 - wp.exp(-thick))
            warm = 0.5 + 0.5 * _noise(q * 0.6 + wp.vec3(0.0, 21.0, 0.0))
            colour = wp.vec3(0.92, 0.80, 0.72) * (1.0 - warm) + wp.vec3(
                0.90, 0.60, 0.50
            ) * warm
            light += colour * (part * _beam(g, q + g.top, g.eye))
            through -= part
    return wp.vec4(light[0], light[1], light[2], through)


@wp.struct
class Sheet:
    """One picture in parts, so that only its noisy parts are smoothed."""

    tag: wp.array(dtype=int)  # of the first surface, 0 for none
    depth: wp.array(dtype=float)
    normal: wp.array(dtype=wp.vec3)
    lit: wp.array(dtype=wp.vec3)  # light of the lamp if nothing cast a shadow
    tint: wp.array(dtype=wp.vec3)  # colour that meets the light of other surfaces
    noisy: wp.array(dtype=wp.vec4)  # that light, and the share of the lamp seen
    rest: wp.array(dtype=wp.vec3)  # small highlights, loose fibres, all of an edge


@wp.kernel
def _survey(g: Stage, pixels: wp.array(dtype=int), s: Sheet):
    """First surface at the middle of each pixel."""
    i = pixels[wp.tid()]
    x = float(i % g.width) + 0.5 - 0.5 * float(g.width)
    y = float(i // g.width) + 0.5 - 0.5 * float(g.width)
    d = _ray(g, x, y)
    h = _cast(g, g.eye, d, 140.0, 0.0)
    if g.turning != 0:
        # Many turns fill the ball that the edges sweep.
        m = g.eye - g.tip
        b = wp.dot(m, d)
        q = b * b - wp.dot(m, m) + g.radius * g.radius
        if q > 0.0:
            t = -b - wp.sqrt(q)
            if h.t < 0.0 or t < h.t:
                h.t = t
                h.tag = g.head
                h.n = wp.normalize(m + d * t)
    if h.t > 0.0:
        s.tag[i] = h.tag
        s.depth[i] = h.t * wp.dot(d, g.front)
        s.normal[i] = h.n


@wp.func
def _spot(g: Stage, z: float):
    """Pixels over which the lens spreads a point at this depth."""
    if z <= 0.0:
        return 0.0
    return LENS_MM * g.focal * wp.abs(1.0 / z - 1.0 / g.work)


@wp.func
def _border(g: Stage, s: Sheet, i: int):
    """How far around a pixel other surfaces mix into it, or 0 inside a surface."""
    wide = _spot(g, s.depth[i])
    for a in range(-1, 2):
        for b in range(-1, 2):
            j = i + 4 * (a + b * g.width)
            if j >= 0 and j < g.width * g.width:
                wide = wp.max(wide, _spot(g, s.depth[j]))
    reach = 1 + wp.min(3, int(wide))
    for a in range(-reach, reach + 1):
        for b in range(-reach, reach + 1):
            j = i + a + b * g.width
            if j < 0 or j >= g.width * g.width:
                continue
            if s.tag[j] != s.tag[i] or wp.abs(s.depth[j] - s.depth[i]) > 0.12 * float(
                wp.max(1, wp.max(wp.abs(a), wp.abs(b)))
            ):
                return reach
    return 0


@wp.kernel
def _expose(
    g: Stage,
    pixels: wp.array(dtype=int),
    effort: int,
    s: Sheet,
    edge: wp.array(dtype=int),
):
    i = pixels[wp.tid()]
    state = wp.rand_init(911, i)
    j0 = wp.randf(state)
    j1 = wp.randf(state)
    j2 = wp.randf(state)
    j3 = wp.randf(state)
    j4 = wp.randf(state)
    j5 = wp.randf(state)
    j6 = wp.randf(state)
    px = float(i % g.width) - 0.5 * float(g.width)
    py = float(i // g.width) - 0.5 * float(g.width)
    # Rays per pixel and points of the lamp per ray.
    views = 2 * effort
    lights = 2
    moving = g.turning != 0 and s.tag[i] == g.head
    reach = _border(g, s, i)
    border = reach > 0 and not moving
    if border:
        edge[i] = 1
        views = (4 + 4 * reach) * effort
    if moving:
        views = 8 * effort
        lights = 1
    lit = wp.vec3(0.0)
    tint = wp.vec3(0.0)
    other_light = wp.vec3(0.0)
    seen = float(0.0)
    full = float(0.0)
    rest = wp.vec3(0.0)
    for a in range(views):
        n1 = float(a) + 1.0
        x = px + _frac(j0 + n1 * 0.7548777)
        y = py + _frac(j1 + n1 * 0.5698403)
        # A point at the working distance stays sharp wherever the ray starts.
        lens = LENS_MM * wp.sqrt(_frac(j2 + n1 * 0.8191725))
        phi = 6.2831853 * _frac(j3 + n1 * 0.6710436)
        shift = g.right * (lens * wp.cos(phi)) + g.down * (lens * wp.sin(phi))
        o = g.eye + shift
        d = wp.normalize(_ray(g, x, y) * g.work - shift)
        turn = float(0.0)
        if g.turning != 0:
            turn = 6.2831853 * _frac(j4 + n1 * 0.6180340)
        m = Matter()
        through = float(0.0)
        flat = wp.vec3(0.0)
        gloss = wp.vec3(0.0)
        bounce = wp.vec3(0.0)
        mine = float(0.0)
        whole = float(0.0)
        looks = int(0)
        # Step 0 is what the lens sees. The others are looks from there at the
        # surfaces that send light to it.
        step = int(0)
        at = wp.vec3(0.0)
        out = wp.vec3(0.0)
        view = -d
        ray = d
        share = wp.vec3(0.0)
        while step <= looks:
            h = _cast(g, o, ray, 140.0, turn)
            points = int(1)
            if step == 0:
                end = h.t
                if h.t < 0.0:
                    end = 140.0
                veiled = wp.vec4(0.0, 0.0, 0.0, 1.0)
                if g.flesh != 0:
                    veiled = _wisps(g, o, d, end, _frac(j6 + n1 * 0.6180340))
                rest += wp.vec3(veiled[0], veiled[1], veiled[2])
                through = veiled[3]
                if h.t < 0.0 or through < 0.01:
                    break
                at = o + d * h.t
                out = h.n
                m = _matter(g, at, h, turn)
                points = lights * (1 + 2 * m.metal)
                looks = 1 + m.metal
            if h.t > 0.0:
                p = o + ray * h.t
                for b in range(points):
                    n2 = float(a * points + b) + 1.0
                    u = _frac(j5 + n2 * 0.7548777 + 0.37 * float(step))
                    lamp = _lamp(g, u, _frac(j6 + n2 * 0.5698403))
                    way = lamp - p
                    far = wp.length(way)
                    way = way / far
                    power = _power(g, p, lamp, u)
                    lit_up = _open(g, p + h.n * 0.02, way, far, turn)
                    if step == 0:
                        c = (wp.dot(m.n, way) + m.wrap) / (1.0 + m.wrap)
                        soft = power * wp.max(0.0, c)
                        flat += m.colour * soft
                        whole += soft + 1.0e-6
                        if lit_up:
                            mine += soft + 1.0e-6
                            shine = _ggx(m, view, way) * power
                            for k in range(3):
                                gloss[k] += wp.min(shine[k], 6.0)
                    else:
                        # What third surfaces add is spread evenly.
                        light = 0.15 * power
                        if lit_up:
                            light += power * wp.max(0.0, wp.dot(h.n, way))
                        back = _plain(h.tag, p - g.top, g.layers) * light
                        bounce += wp.cw_mul(share, back) / float(looks)
                if step == 0:
                    flat = flat * (through / float(points))
                    gloss = gloss * (through / float(points))
            step += 1
            if step > looks:
                break
            side = wp.cross(m.n, m.grain)
            n2 = float(a * looks + step)
            w0 = _frac(j2 + n2 * 0.4142136)
            f = 6.2831853 * _frac(j0 + n2 * 0.7320508)
            share = wp.vec3(1.35)
            if m.metal == 1:
                # Mirror direction, spread by the roughness of the metal.
                r = wp.min(3.0, wp.sqrt(w0 / wp.max(1.0e-4, 1.0 - w0)))
                half = wp.normalize(
                    m.n
                    + m.grain * (r * m.along * m.along * wp.cos(f))
                    + side * (r * m.rough * m.rough * wp.sin(f))
                )
                ray = d - half * (2.0 * wp.dot(d, half))
                rise = wp.pow(1.0 - wp.max(0.0, wp.dot(view, half)), 5.0)
                share = m.f0 + (wp.vec3(1.0) - m.f0) * rise
            else:
                st = wp.sqrt(w0)
                ray = m.n * wp.sqrt(1.0 - w0)
                ray += (m.grain * wp.cos(f) + side * wp.sin(f)) * st
            # A rough mirror seen from the side sends some rays into itself. They
            # leave it at the second try. Dropped, they would draw a dark line
            # along every shaft.
            down = wp.dot(ray, out)
            if down < 0.0:
                ray -= out * (2.0 * down)
                share = wp.cw_mul(share, m.f0)
            ray = wp.normalize(ray)
            o = at + out * 0.02
        if through < 0.01 or whole == 0.0:
            continue
        if m.metal == 0 and (border or moving):
            bounce = wp.cw_mul(m.colour, bounce)
        if border:
            rest += flat * (mine / whole) + gloss + bounce * through
        elif m.metal == 1 or moving:
            other_light += bounce + (flat * (mine / whole) + gloss) / through
            tint += wp.vec3(through)
            seen += 1.0
            full += 1.0
        else:
            lit += flat
            rest += gloss
            other_light += bounce
            tint += m.colour * through
            seen += mine
            full += whole
    n = 1.0 / float(views)
    s.lit[i] = lit * n
    s.tint[i] = tint * n
    s.rest[i] = rest * n
    other_light *= n
    s.noisy[i] = wp.vec4(
        other_light[0], other_light[1], other_light[2], seen / wp.max(full, 1.0e-6)
    )


@wp.kernel
def _settle(
    pixels: wp.array(dtype=int),
    width: int,
    step: int,
    s: Sheet,
    edge: wp.array(dtype=int),
    out: wp.array(dtype=wp.vec4),
):
    """Smooth the noisy part over pixels of the same surface and direction."""
    i = pixels[wp.tid()]
    if edge[i] != 0 or s.tag[i] == 0:
        return
    total = wp.vec4(0.0)
    weight = float(0.0)
    x = i % width
    y = i // width
    for a in range(-2, 3):
        for b in range(-2, 3):
            u = x + a * step
            v = y + b * step
            if u < 0 or v < 0 or u >= width or v >= width:
                continue
            j = v * width + u
            if edge[j] != 0 or s.tag[j] != s.tag[i]:
                continue
            w = wp.exp(-0.35 * float(a * a + b * b))
            w *= wp.exp(-wp.abs(s.depth[j] - s.depth[i]) / (0.05 * float(step)))
            w *= wp.pow(wp.max(0.0, wp.dot(s.normal[i], s.normal[j])), 24.0)
            total += s.noisy[j] * w
            weight += w
    out[i] = total / wp.max(weight, 1.0e-6)


@wp.func
def _sum(s: Sheet, i: int):
    q = s.noisy[i]
    around = wp.cw_mul(s.tint[i], wp.vec3(q[0], q[1], q[2]))
    return s.lit[i] * q[3] + around + s.rest[i]


@wp.kernel
def _gather(
    pixels: wp.array(dtype=int),
    width: int,
    s: Sheet,
    edge: wp.array(dtype=int),
    out: wp.array(dtype=wp.vec3),
):
    i = pixels[wp.tid()]
    out[i] = _sum(s, i)
    if edge[i] != 0:
        # The few rays of an edge are averaged with the edge beside them, across
        # it as well. Kept apart, the two sides would show the steps of the pixels.
        total = out[i] * 3.0
        weight = float(3.0)
        for a in range(-1, 2):
            for b in range(-1, 2):
                j = i + a + b * width
                if edge[j] != 0:
                    total += _sum(s, j)
                    weight += 1.0
        out[i] = total / weight


@wp.kernel
def _drown(
    g: Stage,
    pixels: wp.array(dtype=int),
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
    drift: float,
    glow: wp.array(dtype=wp.vec3),
    tau: wp.array(dtype=float),
    length: wp.array(dtype=float),
):
    """Matter in the water up to the surface of each pixel. Light passes twice."""
    i = pixels[wp.tid()]
    x = float(i % g.width) + 0.5 - 0.5 * float(g.width)
    y = float(i // g.width) + 0.5 - 0.5 * float(g.width)
    d = _ray(g, x, y)
    eye = g.eye - g.top
    t0 = float(0.0)
    t1 = float(140.0)
    if depth[i] > 0.0:
        t1 = depth[i] / wp.dot(d, g.front)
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
        at = eye + d * (t0 + (float(s) + 0.5) * ds)
        cell = (at - wp.vec3(low)) / h - wp.vec3(0.5)
        grey = veil._at(dust, cell) * ds
        warm = veil._at(fat, cell) * ds
        red = veil._at(blood, (at - corner) / pitch) * ds
        both = grey + warm
        if both > 0.0 or red > 0.0:
            power = wp.min(2.0, _beam(g, at + g.top, g.eye))
            # Threads finer than the lattice change what shines, not what it hides.
            swirl = wp.vec3(at[0], at[1], at[2] + drift) * 1.9
            grey *= 1.0 + 0.55 * _noise(swirl + 0.6 * wp.vec3(_noise(swirl * 0.6)))
            # Half of the extinction is diffraction into almost the same
            # direction. It blurs, but it is not lost. See `immerse`.
            for c in range(3):
                own = 2.0 * stain[c] * red
                left = wp.exp(-path - 2.0 * stain[c] * whole)
                share = (1.0 - wp.exp(-both - own)) / (both + own)
                body = pale[c] * grey + ochre[c] * warm + deep[c] * own
                light[c] += power * left * share * body
            path += both
            whole += red
    glow[i] = light
    tau[i] = path
    length[i] = whole


@wp.func
def _seen(picture: wp.array(dtype=wp.vec3), width: int, x: float, y: float):
    """The picture between four pixels."""
    end = float(width) - 1.001
    x = wp.clamp(x, 0.0, end)
    y = wp.clamp(y, 0.0, end)
    i = int(x)
    j = int(y)
    u = x - float(i)
    v = y - float(j)
    k = j * width + i
    top = picture[k] * (1.0 - u) + picture[k + 1] * u
    low = picture[k + width] * (1.0 - u) + picture[k + width + 1] * u
    return top * (1.0 - v) + low * v


@wp.kernel
def _specks(
    g: Stage,
    uv: wp.array(dtype=wp.vec2),
    z: wp.array(dtype=float),
    axes: wp.array(dtype=wp.vec2),
    angle: wp.array(dtype=float),
    mineral: wp.array(dtype=int),
    seed: wp.array(dtype=int),
    nearest: wp.array(dtype=wp.int64),
    behind: wp.array(dtype=wp.vec3),
    depth: wp.array(dtype=float),
    light: wp.array(dtype=wp.vec3),
):
    """Chips and drops large enough to be seen one by one.

    A drop of marrow fat bends light only a little more than saline does. It shows
    the scene behind it, turned round and small, with a faint yellow tint.
    """
    k = wp.tid()
    if nearest[k] == wp.int64(veil.NOTHING):
        return
    i = int(nearest[k] % wp.int64(veil.BASE))
    if depth[k] > 0.0 and z[i] > depth[k] + 0.15:
        return
    x = float(k % g.width)
    y = float(k // g.width)
    u = x - uv[i][0]
    v = y - uv[i][1]
    c = wp.cos(angle[i])
    s = wp.sin(angle[i])
    a = (u * c + v * s) / axes[i][0]
    b = (v * c - u * s) / axes[i][1]
    half = 0.5 * float(g.width)
    d = _ray(g, x + 0.5 - half, y + 0.5 - half)
    power = wp.min(2.0, _beam(g, g.eye + d * (z[i] / wp.dot(d, g.front)), g.eye))
    if mineral[i] == 1:
        face = veil._stone(a, b, seed[i])
        nx = -(face[1] * c - face[2] * s)
        ny = -(face[1] * s + face[2] * c)
        n = wp.normalize(wp.vec3(nx, ny, 1.0))
        lit = 0.40 + 0.74 * wp.max(0.0, wp.dot(n, wp.vec3(-0.21, -0.26, 0.943)))
        tone = wp.randf(wp.rand_init(97, seed[i]), 0.86, 1.05)
        light[k] = wp.vec3(0.80, 0.70, 0.54) * (lit * tone * power)
    else:
        r = wp.min(0.995, wp.sqrt(a * a + b * b))
        size = z[i] * axes[i][0] / g.focal  # radius in mm
        bend = 2.0 * (wp.asin(r) - wp.asin(r / BEND))
        gap = float(6.0)
        if depth[k] > 0.0:
            gap = wp.clamp(depth[k] - z[i], size, 6.0)
        # Where the bent ray meets the scene, from the middle of the drop.
        reach = r - gap / size * wp.tan(wp.min(1.2, bend))
        reach = wp.max(reach, -3.0 / size) * z[i] / (z[i] + gap)
        way = reach / wp.max(r, 0.02)
        seen = _seen(behind, g.width, uv[i][0] + u * way, uv[i][1] + v * way)
        path = 2.0 * size * wp.sqrt(1.0 - r * r)
        out = wp.vec3(0.0)
        for e in range(3):
            left = wp.exp(-FAT[e] * path)
            out[e] = seen[e] * left + power * TALLOW[e] * (1.0 - wp.exp(-0.9 * path))
        # Rays that graze the rim are turned away.
        rim = 1.0 - 0.45 * wp.pow(r, 14.0)
        spark = wp.exp(-(a * a + b * b) * 26.0) * 0.30 * power
        out = out * rim + wp.vec3(spark, spark, 0.92 * spark)
        cover = wp.clamp((1.0 - r) * axes[i][0] + 0.25, 0.0, 1.0)
        light[k] = light[k] * (1.0 - cover) + out * cover
    depth[k] = wp.where(depth[k] > 0.0, wp.min(z[i], depth[k]), z[i])


def specks(g, light, depth, source, ids, xyz, status, time_s, camera=CAM):
    """The light with every grain and drop in it, and the nearest depth."""
    at, d, mineral, angle, seed = veil.pieces(source, ids, xyz, status, time_s)
    if len(at) >= veil.BASE:
        raise ValueError("Too many grains for one picture")
    uv, z = project(at.reshape(-1, 3), camera)
    keep = (z > 1.0) & (abs(uv - 0.5 * SIZE) < 0.6 * SIZE).all(axis=1)
    if not keep.any():
        return light, depth
    uv, z, d, mineral = uv[keep], z[keep], d[keep], mineral[keep]
    angle, seed = angle[keep], seed[keep]
    radius = np.maximum(0.5 * g.focal * d / z, 0.75)
    stretch = np.where(mineral, 1.12 + 0.36 * veil._chance(seed, 11), 1.0)
    shape = [
        wp.array(uv, dtype=wp.vec2),
        wp.array(z, dtype=float),
        wp.array(np.stack([radius * stretch, radius / stretch], 1), dtype=wp.vec2),
        wp.array(angle, dtype=float),
        wp.array(mineral, dtype=int),
        wp.array(seed, dtype=int),
    ]
    count = SIZE * SIZE
    nearest = wp.full(count, veil.NOTHING, dtype=wp.int64)
    inputs = [*shape, SIZE, nearest]
    wp.launch(veil._stamp, len(z), inputs=inputs, record_tape=False)
    behind, new = (wp.array(light.reshape(-1, 3), dtype=wp.vec3) for _ in range(2))
    near = wp.array(depth.ravel(), dtype=float)
    inputs = [g, *shape, nearest, behind, near, new]
    wp.launch(_specks, count, inputs=inputs, record_tape=False)
    return new.numpy().reshape(light.shape), near.numpy().reshape(depth.shape)


def _tiles():
    """Pixels of the round view in blocks of 8 x 4. Neighbours then run together."""
    y, x = np.nonzero(APERTURE)
    order = np.lexsort((x % 8, y % 4, x // 8, y // 4))
    return (y * SIZE + x)[order].astype(np.int32)


ACTIVE = _tiles()


class Lens:
    """Draws replay frames in place of the first-hit renderer of scope.optics."""

    def __init__(self, device=None, *, camera=CAM, effort=1):
        wp.init()
        self.device = wp.get_device(
            device or ("cuda" if wp.is_cuda_available() else "cpu")
        )
        self.camera, self.effort = camera, effort

    def stage(
        self, parts, head, *, tip, rot, mill, turning, lamina, dust=None, flesh=False
    ):
        """The scene on the device, and what has to stay alive while it is used."""
        v, f, n, tags = combine(parts)
        hv, hf, hn, _ = head
        camera = self.camera
        place, swell = piece(lamina)
        g = Stage()
        g.tri = wp.array(f.ravel(), dtype=int)
        still = wp.Mesh(points=wp.array(v, dtype=wp.vec3), indices=g.tri)
        g.mesh = still.id
        g.normal = wp.array(n, dtype=wp.vec3)
        g.tag = wp.array(tags, dtype=int)
        g.burr_tri = wp.array(np.asarray(hf, np.int32).ravel(), dtype=int)
        burr = wp.Mesh(
            points=wp.array(np.asarray(hv, np.float32), dtype=wp.vec3),
            indices=g.burr_tri,
        )
        g.burr = burr.id
        g.burr_normal = wp.array(np.asarray(hn, np.float32), dtype=wp.vec3)
        g.head = BURR if mill.burr == "fluted" else GRIT
        g.tip = wp.vec3(*map(float, tip))
        g.x, g.y, g.axis = (wp.vec3(*map(float, rot[:, k])) for k in range(3))
        g.radius = float(mill.radius) * 1.01
        g.turning = int(turning)
        g.eye = wp.vec3(*map(float, camera.origin))
        g.right, g.down, g.front = (wp.vec3(*map(float, a)) for a in camera.axes)
        g.focal, g.warp_k, g.width = float(camera.focal * SIZE / 480), K, SIZE
        g.work = float(np.linalg.norm(np.subtract(camera.target, camera.origin)))
        edge = math.atan(0.5 * SIZE / g.focal)
        g.beam = math.log(RIM) / math.log(math.cos(edge))
        g.top = wp.vec3(*TOP)
        g.layers = wp.vec3(lamina.thickness, lamina.shell, lamina.transition)
        g.place, g.swell = wp.vec3(*place), swell
        g.flesh = int(flesh)
        g.dust = wp.zeros((COUNT,) * 3, dtype=float) if dust is None else dust
        g.low, g.h = LOW, CELL
        g.seed = wp.uint32(77)
        return g, (still, burr)

    def picture(self, parts, head, *, chips=None, water=None, time_s=0.0, **scene):
        """8-bit RGB and the depth of each first surface.

        `head` is the burr in its own frame and `parts` is everything else.
        `chips` are grains that fly in air, `water` a source and its snapshot.
        """
        with wp.ScopedDevice(self.device):
            g, alive = self.stage(parts, head, **scene)
            light, depth = expose(g, self.effort)
            if water is not None:
                light, depth = immerse(g, light, depth, *water, time_s, self.camera)
            elif chips is not None and len(chips):
                light, depth = airborne(g, light, depth, chips, self.camera)
            del alive
        return develop(light), depth


def expose(g, effort=1):
    """Linear light and depth at every pixel, SIZE x SIZE."""
    n = SIZE * SIZE
    s = Sheet()
    s.tag, edge = (wp.zeros(n, dtype=int) for _ in range(2))
    s.depth = wp.zeros(n, dtype=float)
    s.normal, s.lit, s.tint, s.rest = (wp.zeros(n, dtype=wp.vec3) for _ in range(4))
    s.noisy, spare = (wp.zeros(n, dtype=wp.vec4) for _ in range(2))
    out = wp.zeros(n, dtype=wp.vec3)
    pixels = wp.array(ACTIVE, dtype=int)
    m = len(ACTIVE)
    wp.launch(_survey, m, inputs=[g, pixels, s], record_tape=False)
    wp.launch(_expose, m, inputs=[g, pixels, effort, s, edge], record_tape=False)
    for step in (1, 2, 4, 8):
        wp.launch(
            _settle, m, inputs=[pixels, SIZE, step, s, edge, spare], record_tape=False
        )
        s.noisy, spare = spare, s.noisy
    wp.launch(_gather, m, inputs=[pixels, SIZE, s, edge, out], record_tape=False)
    return (
        out.numpy().reshape(SIZE, SIZE, 3).copy(),
        s.depth.numpy().reshape(SIZE, SIZE).copy(),
    )


def soak(g, source, snap, depth, time_s=0.0):
    """Matter too fine to be seen one by one, up to the surface of each pixel:
    optical depth of one way, length of whole blood in mm, light sent back."""
    hung = (snap.status == SUSPENDED) & veil.below_roof(snap.xyz)
    hung &= source.diameter_mm[snap.ids] < veil.FINE_MM
    dust, fat = veil._spread(source, snap.ids[hung], snap.xyz[hung])
    blood = getattr(snap, "blood", None)
    blood = np.zeros((1, 1, 1)) if blood is None else blood
    pitch = getattr(snap, "pitch_mm", veil.CELL)
    glow = wp.zeros(SIZE * SIZE, dtype=wp.vec3)
    tau, length = (wp.zeros(SIZE * SIZE, dtype=float) for _ in range(2))
    wp.launch(
        _drown,
        dim=len(ACTIVE),
        inputs=[
            g,
            wp.array(ACTIVE, dtype=int),
            veil.LOW,
            veil.CELL,
            veil.STEP_MM,
            dust,
            fat,
            wp.array(blood, dtype=float),
            wp.vec3(*(-0.5 * pitch * (np.array(blood.shape) - 1))),
            float(pitch),
            wp.array(depth.ravel(), dtype=float),
            wp.vec3(*MILK),
            wp.vec3(*np.square(veil.OCHRE)),
            wp.vec3(*veil.STAIN),
            wp.vec3(*np.square(veil.DEEP)),
            1.3 * float(time_s),
            glow,
            tau,
            length,
        ],
        record_tape=False,
    )
    tau, length = (a.numpy().reshape(SIZE, SIZE) for a in (tau, length))
    return tau, length, glow.numpy().reshape(SIZE, SIZE, 3)


def _even(depth, *parts):
    """An edge mixes two depths in one pixel. The haze before it is mixed alike."""
    z = np.where(depth > 0.0, depth, 140.0).astype(np.float32)
    box = np.ones((5, 5), "u1")
    step = cv.dilate(z, box) - cv.erode(z, box) > 0.3
    out = []
    for a in parts:
        a = a.copy()
        a[step] = cv.GaussianBlur(a, (5, 5), 1.1)[step]
        out.append(a)
    return out


def immerse(g, light, depth, source, snap, time_s, camera=CAM):
    """The same light after its way through the water, and the nearest depth."""
    solid = (snap.status == SUSPENDED) & veil.below_roof(snap.xyz)
    solid |= snap.status == DEPOSITED
    solid &= source.diameter_mm[snap.ids] >= veil.FINE_MM
    ids, xyz, state = snap.ids[solid], snap.xyz[solid], snap.status[solid]
    light, depth = specks(g, light, depth, source, ids, xyz, state, time_s, camera)
    tau, length, glow = _even(depth, *soak(g, source, snap, depth, time_s))
    # Light passes the water twice. The meter, and the picture made with veil.py,
    # count one way and take the values of the picture as roots of the light.
    light = light * np.exp(-2.0 * length[..., None] * np.array(veil.STAIN))
    sharp = light * np.exp(-2.0 * tau[..., None])
    blurred = light * np.exp(-tau[..., None]) - sharp
    blurred = cv.GaussianBlur(blurred.astype(np.float32), (0, 0), SPREAD * g.focal)
    return (sharp + blurred + glow).astype(np.float32), depth


def airborne(g, light, depth, chips, camera=CAM):
    """Flying chips, one row each with a place in mm and a diameter."""
    n = len(chips)
    d = np.asarray(chips[:, 3], float)
    source = SimpleNamespace(
        diameter_mm=d, volume_mm3=np.pi / 6.0 * d**3 * 1.0001, phase=np.full(n, MINERAL)
    )
    ids, flying = np.arange(n), np.full(n, SUSPENDED)
    at = chips[:, :3] - TOP
    return specks(g, light, depth, source, ids, at, flying, 0.0, camera)


# Each colour of a camera also takes in some light of the others. Without it deep
# red blood would have no other colour at all, which no camera shows.
SENSOR = np.array([[0.91, 0.07, 0.02], [0.07, 0.86, 0.07], [0.02, 0.09, 0.89]]).T
IRIS = np.clip((0.975**2 - R2) * 42.0, 0.0, 1.0)[:, :, None].astype(np.float32)
FALL = (1.0 - 0.38 * np.minimum(R2, 1.0) ** 2)[:, :, None].astype(np.float32)


def develop(light, gain=EXPOSURE):
    """Camera response: slight blur, flare, soft shoulder, edge enhancement."""
    x = (np.maximum(light, 0.0) @ SENSOR).astype(np.float32) * (gain * FALL)
    x = cv.GaussianBlur(x, (0, 0), 0.75)
    small = (SIZE // 6, SIZE // 6)
    bright = np.minimum(np.maximum(x - 0.8, 0.0), 6.0)
    bright = cv.resize(bright, small, interpolation=cv.INTER_AREA)
    flare = cv.GaussianBlur(bright, (0, 0), 3.0) + 0.4 * cv.GaussianBlur(
        bright, (0, 0), 12.0
    )
    x = x + 0.06 * cv.resize(flare, (SIZE, SIZE))
    y = (1.0 - np.exp(-1.25 * x)) ** (1.0 / GAMMA)
    y += CHROMA * (y - y.mean(axis=2, keepdims=True))
    y += CRISP * (y - cv.GaussianBlur(y, (0, 0), 1.6))
    return np.rint(255.0 * np.clip(y * IRIS, 0.0, 1.0)).astype("u1")
