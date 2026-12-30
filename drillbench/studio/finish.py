"""What each surface of the lit endoscope picture looks like. Display only.

Colours are linear reflectances and assumptions, like relief and gloss. Nothing
here enters a force, a particle, a flow or a visibility result.
"""

from ..engine import wp
from .facies import DURA, FLAVUM, MUSCLE, _dusted, _edge, _relief
from .struts import _ramp

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

BURR, GRIT = 95, 96  # head of a fluted and of a diamond burr
STEEL = 90  # this tag and all above are metal
TUBE = 94


@wp.struct
class Matter:
    colour: wp.vec3  # linear reflectance
    f0: wp.vec3  # mirror reflectance at normal incidence, in water
    n: wp.vec3
    rough: float
    along: float  # roughness along the grain, for turned metal
    grain: wp.vec3
    wrap: float  # light that enters beside the lit side
    metal: int


@wp.func
def _hash(x: int, y: int, z: int):
    """A gradient for one corner, with parts from -1 to 1."""
    h = wp.uint32(x) * wp.uint32(73856093)
    h = h ^ (wp.uint32(y) * wp.uint32(19349663)) ^ (wp.uint32(z) * wp.uint32(83492791))
    h = (h ^ (h >> wp.uint32(13))) * wp.uint32(1274126177)
    h = h ^ (h >> wp.uint32(16))
    k = 1.0 / 511.5
    low = wp.uint32(1023)
    return wp.vec3(
        float(h & low) * k - 1.0,
        float((h >> wp.uint32(10)) & low) * k - 1.0,
        float((h >> wp.uint32(20)) & low) * k - 1.0,
    )


@wp.func
def _noise(p: wp.vec3):
    """Gradient noise, about -1 to 1. The built-in one draws its gradients with
    sines and is several times longer. Dozens of it take a minute to compile."""
    x = wp.floor(p[0])
    y = wp.floor(p[1])
    z = wp.floor(p[2])
    u = wp.vec3(p[0] - x, p[1] - y, p[2] - z)
    w = wp.vec3(
        u[0] * u[0] * u[0] * (u[0] * (u[0] * 6.0 - 15.0) + 10.0),
        u[1] * u[1] * u[1] * (u[1] * (u[1] * 6.0 - 15.0) + 10.0),
        u[2] * u[2] * u[2] * (u[2] * (u[2] * 6.0 - 15.0) + 10.0),
    )
    total = float(0.0)
    for k in range(8):
        a = k & 1
        b = (k >> 1) & 1
        c = k >> 2
        d = wp.vec3(u[0] - float(a), u[1] - float(b), u[2] - float(c))
        part = wp.dot(_hash(int(x) + a, int(y) + b, int(z) + c), d)
        part *= wp.where(a == 1, w[0], 1.0 - w[0])
        part *= wp.where(b == 1, w[1], 1.0 - w[1])
        part *= wp.where(c == 1, w[2], 1.0 - w[2])
        total += part
    return total


@wp.func
def _smooth(p: wp.vec3):
    """Three octaves, about -1 to 1."""
    a = _noise(p) + 0.5 * _noise(p * 2.03 + wp.vec3(7.1, 0.0, 0.0))
    return 0.62 * (a + 0.25 * _noise(p * 4.1 + wp.vec3(0.0, 3.7, 0.0)))


@wp.func
def _mix(a: wp.vec3, b: wp.vec3, t: float):
    return a * (1.0 - t) + b * t


@wp.func
def _wave(x: float, y: float):
    """The same unevenness as embed.rim."""
    a = wp.sin(1.7 * x + 0.6 * y + 0.4) + wp.sin(-0.7 * x + 1.9 * y + 2.1)
    b = wp.sin(3.1 * x - 1.3 * y + 1.2) + wp.sin(1.1 * x + 3.7 * y + 0.3)
    return (a + 0.6 * b) / 3.2


@wp.func
def _bank(x: float, y: float):
    """Height of the surrounding tissue, as in embed.rim, and its share 0 to 1."""
    out = wp.max(wp.abs(x) - 4.0, wp.abs(y) - 5.0)
    wave = _wave(x, y)
    rise = _ramp(0.0, 1.0, (out + 0.75 + 0.25 * wave) / 1.1)
    return wp.vec2(-0.12 + rise * (0.56 + 0.22 * wave), rise)


@wp.func
def _drift(s: wp.vec3):
    """Torn tissue has no common direction. Its fibres bend and fan out."""
    q = s + 1.5 * wp.vec3(
        _noise(s * 0.21), _noise(s * 0.21 + wp.vec3(0.0, 8.3, 0.0)), 0.0
    )
    return q + 0.45 * wp.vec3(
        _noise(s * 0.8 + wp.vec3(2.0, 0.0, 0.0)),
        _noise(s * 0.8 + wp.vec3(0.0, 0.0, 5.0)),
        0.0,
    )


@wp.struct
class Tuft:
    high: float  # height in mm
    own: float  # a value from 0 to 1 that belongs to this tuft
    gap: float  # 1 in the clefts between tufts


@wp.func
def _tuft(s: wp.vec3):
    """Torn tissue: tufts that lie across each other, each with its own fibres."""
    q = wp.vec2(s[0], s[1]) * 0.62
    q += 0.30 * wp.vec2(
        _noise(s * 0.9), _noise(s * 0.9 + wp.vec3(0.0, 0.0, 5.0))
    )
    i = int(wp.floor(q[0]))
    j = int(wp.floor(q[1]))
    best = float(-9.0)
    second = float(-9.0)
    own = float(0.0)
    along = float(0.0)
    across = float(0.0)
    for x in range(-2, 3):
        for y in range(-2, 3):
            r = wp.rand_init(1913, (i + x) * 7919 + (j + y) * 104729)
            a = q[0] - float(i + x) - wp.randf(r)
            b = q[1] - float(j + y) - wp.randf(r)
            turn = 6.2831853 * wp.randf(r)
            c = wp.cos(turn)
            d = wp.sin(turn)
            u = a * c + b * d
            v = b * c - a * d
            wide = 0.45 + 0.5 * wp.randf(r)
            value = wp.randf(r)
            high = 0.5 * wp.randf(r) + 0.5 - 0.5 * u * u - 0.5 * v * v / (wide * wide)
            if high > best:
                second = best
                best = high
                own = value
                along = u
                across = v
            elif high > second:
                second = high
    out = Tuft()
    out.own = own
    out.gap = 1.0 - _ramp(0.0, 0.22, best - second)
    p = wp.vec3(across * 5.0, along * 1.1, own * 37.0)
    p[0] += 1.6 * _noise(wp.vec3(across * 0.7, along * 1.9, own * 11.0))
    bundle = _noise(wp.cw_mul(p, wp.vec3(0.7, 0.8, 1.0)))
    fibre = 1.0 - wp.abs(_noise(wp.cw_mul(p, wp.vec3(1.7, 1.0, 1.0))))
    hair = 1.0 - wp.abs(_noise(wp.cw_mul(p, wp.vec3(4.3, 1.6, 1.0))))
    # Fibres surface and dive again, so no line runs the length of a tuft.
    here = _ramp(-0.25, 0.35, _noise(wp.vec3(across * 2.7, along * 2.9, own * 19.0)))
    out.high = (
        0.55 * wp.max(best, -0.4)
        + 0.13 * bundle
        + 0.045 * here * fibre * fibre * fibre
        + 0.016 * here * wp.pow(hair, 5.0)
        - 0.05 * out.gap
    )
    return out


@wp.func
def _lobules(s: wp.vec3, seed: int):
    """Fat lies in small rounded lobules. Height 0 to 1 and the lobule's own value."""
    q = s * 1.25
    b = wp.vec3i(int(wp.floor(q[0])), int(wp.floor(q[1])), int(wp.floor(q[2])))
    best = float(9.0)
    own = float(0.0)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                c = b + wp.vec3i(x, y, z)
                r = wp.rand_init(seed, c[0] * 7919 + c[1] * 104729 + c[2] * 1299709)
                e = wp.vec3(
                    float(c[0]) + wp.randf(r) - q[0],
                    float(c[1]) + wp.randf(r) - q[1],
                    float(c[2]) + wp.randf(r) - q[2],
                )
                f = wp.dot(e, e)
                if f < best:
                    best = f
                    own = wp.randf(r)
    return wp.vec2(wp.sqrt(wp.max(0.0, 1.0 - best)), own)


@wp.func
def _flesh(s: wp.vec3, n: wp.vec3):
    """Muscle, fascia and fat after they were stripped from the bone."""
    m = Matter()
    here = _tuft(s)
    e = 0.03
    slope = wp.vec3(0.0)
    for j in range(2):
        near = s
        near[j] += e
        slope[j] = (_tuft(near).high - here.high) / e
    fat = _ramp(0.03, 0.17, _smooth(s * 0.42 + wp.vec3(5.0, 0.0, 3.0)))
    blood = _ramp(-0.02, 0.24, _smooth(s * 0.55 + wp.vec3(0.0, 0.0, 31.0)))
    tone = _smooth(s * 1.7 + wp.vec3(0.0, 13.0, 0.0))
    red = _mix(wp.vec3(0.60, 0.25, 0.20), wp.vec3(0.40, 0.05, 0.04), blood)
    cream = wp.vec3(0.82, 0.64, 0.53) + wp.vec3(0.06, 0.02, -0.03) * tone
    fibrous = _ramp(0.15, 0.75, here.own + 0.5 * tone)
    fibrous *= 1.0 - 0.55 * blood
    colour = _mix(red, cream, fibrous)
    colour *= 1.0 + 0.5 * tone
    colour = _mix(colour, wp.vec3(0.42, 0.075, 0.055), 0.55 * here.gap)
    if fat > 0.02:
        q = s + 0.25 * wp.vec3(_noise(s * 1.9), _noise(s * 1.7), 0.0)
        lobe = _lobules(q, 513)
        yellow = _mix(
            wp.vec3(0.84, 0.52, 0.17), wp.vec3(0.90, 0.71, 0.38), lobe[1]
        ) * (0.50 + 0.55 * lobe[0])
        colour = _mix(colour, yellow, 0.92 * fat)
        for j in range(2):
            near = q
            near[j] += 0.05
            slope[j] = slope[j] * (1.0 - 0.7 * fat) + fat * 0.30 * (
                _lobules(near, 513)[0] - lobe[0]
            ) / 0.05
    m.n = wp.normalize(n - 0.9 * (slope - n * wp.dot(slope, n)))
    # A thin edge on the bone lets the bone shine through.
    thin = wp.exp(-wp.max(0.0, s[2] + 0.55 * here.high - 0.12) / 0.17)
    if wp.abs(s[0]) > 4.0 or wp.abs(s[1]) > 5.0:
        thin = 0.0
    m.colour = _mix(colour, wp.vec3(0.80, 0.58, 0.42), 0.88 * thin)
    m.rough = 0.25
    m.wrap = 0.28
    m.f0 = wp.vec3(0.008)
    return m


@wp.func
def _ligament(s: wp.vec3, n: wp.vec3):
    """Yellow elastic tissue. Its bundles run from one lamina to the next."""
    m = Matter()
    q = s + wp.vec3(0.30 * _noise(s * 0.7) + 0.05 * _noise(s * 3.1), 0.0, 0.0)
    broad = _noise(wp.cw_mul(q, wp.vec3(1.3, 0.22, 1.3)))
    cord = 1.0 - 2.0 * wp.abs(_noise(wp.cw_mul(q, wp.vec3(2.6, 0.30, 2.6))))
    fibre = _noise(wp.cw_mul(q, wp.vec3(7.0, 0.55, 7.0)))
    fine = _noise(wp.cw_mul(q, wp.vec3(19.0, 1.3, 19.0)))
    patch = _smooth(s * 0.6 + wp.vec3(0.0, 0.0, 23.0))
    # Pale where a sheath covers the bundles, deeper yellow between them.
    sheath = _ramp(-0.1, 0.8, 0.5 * cord + patch)
    colour = _mix(wp.vec3(0.68, 0.46, 0.13), wp.vec3(0.82, 0.70, 0.40), sheath)
    m.colour = colour * (1.0 + 0.14 * broad + 0.16 * fibre + 0.12 * fine)
    m.colour = m.colour * (0.86 + 0.20 * wp.max(0.0, cord))
    slope = 0.34 * broad + 0.42 * cord * fibre + 0.26 * fibre + 0.20 * fine
    m.n = wp.normalize(n + wp.vec3(slope, 0.14 * patch, 0.0))
    m.rough = 0.24
    m.wrap = 0.20
    m.f0 = wp.vec3(0.012)
    return m


@wp.func
def _powdered(m: Matter, s: wp.vec3, cover: float, n: wp.vec3):
    """Settled bone powder is pale and dull. It lies in lumps, like wet flour."""
    if cover > 0.0:
        lump = _noise(s * 2.6)
        clot = _noise(s * 7.5 + wp.vec3(5.0, 0.0, 0.0))
        grit = _noise(s * 21.0)
        cover = _ramp(0.16, 0.62, cover * (1.0 + 0.7 * clot + 0.4 * grit))
        tone = 1.0 + 0.10 * lump + 0.16 * clot + 0.20 * grit
        m.colour = _mix(m.colour, wp.vec3(0.78, 0.705, 0.565) * tone, cover)
        m.rough = m.rough + (0.6 - m.rough) * cover
        rugged = wp.vec3(
            _noise(s * 6.0 + wp.vec3(0.0, 31.0, 0.0)) + 0.8 * _noise(s * 17.0),
            _noise(s * 6.0 + wp.vec3(0.0, 0.0, 17.0))
            + 0.8 * _noise(s * 17.0 + wp.vec3(9.0, 0.0, 0.0)),
            0.0,
        )
        m.n = wp.normalize(_mix(m.n, n + 0.55 * rugged, 0.85 * cover))
    return m


@wp.func
def _membrane(s: wp.vec3, n: wp.vec3):
    """Dura: pale, smooth, faintly blue, with vessels that branch lengthwise."""
    m = Matter()
    band = _noise(wp.cw_mul(s, wp.vec3(0.9, 0.16, 0.9)))
    bend = s + wp.vec3(0.5 * _noise(s * 0.45), 0.0, 0.0)
    bend += 0.10 * wp.vec3(_noise(s * 2.3), 0.0, 0.0)
    line = _noise(wp.cw_mul(bend, wp.vec3(1.25, 0.24, 1.25)))
    small = _noise(wp.cw_mul(bend, wp.vec3(3.1, 0.7, 3.1)))
    vessel = wp.max(
        1.0 - _ramp(0.010, 0.045, wp.abs(line)),
        0.55 * (1.0 - _ramp(0.010, 0.05, wp.abs(small))),
    )
    colour = wp.vec3(0.70, 0.645, 0.665) * (1.0 + 0.12 * band)
    m.colour = _mix(colour, wp.vec3(0.42, 0.045, 0.045), 0.8 * vessel)
    u = _smooth(s * 1.1)
    v = _smooth(s * 1.1 + wp.vec3(0.0, 0.0, 9.0))
    m.n = wp.normalize(n + 0.10 * wp.vec3(u, v, 0.0))
    m.rough = 0.19
    m.wrap = 0.3
    m.f0 = wp.vec3(0.009)
    return m


@wp.func
def _swell(s: wp.vec3):
    """Height in mm of the outer face, which the model takes as flat."""
    broad = _noise(s * 0.38)
    dent = _noise(s * 1.05 + wp.vec3(0.0, 0.0, 9.0))
    pit = _noise(s * 3.1 + wp.vec3(4.0, 0.0, 0.0))
    fine = _noise(s * 8.0 + wp.vec3(4.0, 7.0, 0.0))
    return 0.34 * broad + 0.12 * dent + 0.030 * pit + 0.008 * fine


@wp.func
def _bone(
    s: wp.vec3,
    n: wp.vec3,
    layers: wp.vec3,
    place: wp.vec3,
    swell: float,
    seed: wp.uint32,
):
    """Ivory outside, single struts around marrow inside, see facies.py."""
    m = Matter()
    depth = wp.min(-s[2], layers[0] + s[2])
    depth += 0.10 * _noise(s * 0.9) + 0.05 * _noise(s * 2.6)
    spongy = _ramp(layers[1], layers[1] + layers[2], depth)
    cut = _ramp(0.02, 0.14, -s[2])

    tone = _smooth(s * 0.42)
    grain = _smooth(s * 3.3)
    marks = cut * _noise(wp.cw_mul(s, wp.vec3(9.0, 0.9, 9.0)))
    colour = wp.vec3(0.87, 0.69, 0.475) + wp.vec3(0.03, 0.06, 0.10) * tone
    colour *= 1.0 + 0.10 * grain + 0.07 * marks
    rough = 0.34
    e = 0.03
    slope = wp.vec3(0.0)
    if cut < 1.0:
        # Outside, shreds of the periosteum stay on the bone and carry blood.
        q = _drift(s)
        web = 1.0 - wp.abs(_noise(wp.cw_mul(q, wp.vec3(3.4, 0.8, 3.4))))
        web = wp.pow(web, 7.0)
        film = _ramp(-0.12, 0.20, _smooth(s * 0.36 + wp.vec3(0.0, 17.0, 0.0)))
        flush = _ramp(-0.05, 0.28, _smooth(s * 0.8 + wp.vec3(0.0, 0.0, 41.0)))
        speck = _ramp(0.38, 0.62, _noise(s * 5.2 + wp.vec3(0.0, 0.0, 3.0)))
        outer = colour * (1.0 + 0.35 * tone)
        outer = _mix(outer, wp.vec3(0.74, 0.36, 0.26), film * (0.10 + 0.55 * flush))
        outer = _mix(outer, wp.vec3(0.52, 0.13, 0.08), 0.55 * speck * (0.15 + flush))
        outer = _mix(outer, wp.vec3(0.87, 0.75, 0.64), 0.75 * web * (0.15 + film))
        pore = _ramp(0.54, 0.72, _noise(s * 1.9 + wp.vec3(5.0, 0.0, 0.0)))
        outer = _mix(outer, wp.vec3(0.36, 0.06, 0.045), 0.85 * pore)
        colour = _mix(outer, colour, cut)
        rough = 0.23 + 0.11 * cut
        here = _swell(s)
        for j in range(2):
            near = s
            near[j] += e
            slope[j] = (_swell(near) - here) / e
        slope += wp.vec3(0.22 * web * film, 0.0, 0.0)
        slope *= 1.0 - cut
    if spongy > 0.0:
        gap = _edge(s, place, swell, seed)
        strut = 1.0 - _ramp(-0.02, 0.09, gap)
        torn = 0.6 * _noise(s * 2.3) + 0.4 * _noise(s * 6.7)
        paste = 1.0 - _ramp(0.02, 0.20, gap - 0.34 * torn)
        paste *= 0.50 + 0.40 * _noise(s * 15.0)
        fat = _ramp(-0.35, 0.45, _noise(s * 0.7 + wp.vec3(9.0, 0.0, 0.0)))
        marrow = _mix(wp.vec3(0.52, 0.075, 0.07), wp.vec3(0.80, 0.40, 0.19), fat)
        marrow *= (
            1.0 + 0.30 * _noise(s * 4.3) + 0.15 * _noise(s * 11.0)
        )
        marrow *= 1.0 - 0.34 * wp.exp(-wp.max(0.0, gap) / 0.07)
        bone = wp.vec3(0.88, 0.755, 0.55) * (1.0 + 0.12 * _noise(s * 7.0))
        mixed = _mix(marrow, wp.vec3(0.84, 0.60, 0.46), paste)
        colour = _mix(colour, _mix(mixed, bone, strut), spongy)
        rough += (0.18 - 0.34 + 0.16 * wp.max(strut, paste)) * spongy
        here = _relief(s, gap, seed)
        for j in range(3):
            near = s
            near[j] += e
            there = _relief(near, _edge(near, place, swell, seed), seed)
            slope[j] += 0.9 * spongy * (there - here) / e
    # The edges of the burr leave fine steps and small breaks in dense bone.
    steps = _noise(wp.cw_mul(s, wp.vec3(15.0, 2.2, 6.0)))
    slope += (
        (1.0 - spongy) * cut * wp.vec3(0.28 * steps + 0.12 * grain, 0.14 * grain, 0.0)
    )
    m.n = wp.normalize(n - (slope - n * wp.dot(slope, n)))
    m.colour = colour
    m.rough = rough
    m.wrap = 0.16
    m.f0 = wp.vec3(0.0065)
    return m


@wp.func
def _powdered(m: Matter, s: wp.vec3, cover: float, n: wp.vec3):
    """Settled bone powder is pale and dull and fills the relief."""
    if cover > 0.0:
        m.colour = _mix(m.colour, wp.vec3(0.80, 0.735, 0.60), cover)
        m.rough = m.rough + (0.6 - m.rough) * cover
        m.n = wp.normalize(_mix(m.n, n, 0.6 * cover))
    return m


@wp.func
def _metal(a: wp.vec3, n: wp.vec3, axis: wp.vec3, tag: int):
    """`a` is the place in the frame of the tool, whose shaft runs along z."""
    m = Matter()
    m.metal = 1
    m.colour = wp.vec3(0.0)
    m.f0 = wp.vec3(0.60, 0.575, 0.54)
    m.grain = axis
    m.n = n
    if tag == 95:
        m.rough = 0.22
        m.along = 0.36
    elif tag == 96:
        # Diamond grit: every grain has a face of its own.
        q = a * 6.5
        c = wp.vec3i(int(wp.floor(q[0])), int(wp.floor(q[1])), int(wp.floor(q[2])))
        r = wp.rand_init(271, c[0] * 7919 + c[1] * 104729 + c[2] * 1299709)
        turn = wp.vec3(wp.randf(r) - 0.5, wp.randf(r) - 0.5, wp.randf(r) - 0.5)
        m.n = wp.normalize(n + 1.1 * turn)
        m.f0 = wp.vec3(0.42, 0.41, 0.39) * (0.6 + 0.8 * wp.randf(r))
        m.rough = 0.30
        m.along = 0.30
    elif tag == 94:
        m.rough = 0.30
        m.along = 0.72
        m.f0 = wp.vec3(0.52, 0.51, 0.49)
    else:
        # Turning leaves fine rings. They spread light along the shaft.
        ring = _noise(wp.vec3(a[2] * 23.0, 0.5, 0.5))
        m.n = wp.normalize(n + axis * (0.03 * ring))
        m.rough = 0.24
        m.along = 0.68
    m.grain = wp.normalize(m.grain - m.n * wp.dot(m.grain, m.n))
    return m


@wp.func
def _plain(tag: int, s: wp.vec3, layers: wp.vec3):
    """Colour of a surface that is only seen in another one."""
    if tag == 45:
        return wp.vec3(0.78, 0.59, 0.21)
    if tag == 46:
        return wp.vec3(0.67, 0.60, 0.62)
    if tag == 47:
        return wp.vec3(0.64, 0.38, 0.29)
    if tag >= 90:
        return wp.vec3(0.20, 0.20, 0.20)
    spongy = _ramp(
        layers[1], layers[1] + layers[2], wp.min(-s[2], layers[0] + s[2])
    )
    return _mix(wp.vec3(0.80, 0.66, 0.46), wp.vec3(0.58, 0.29, 0.18), spongy)


@wp.func
def _floss(s: wp.vec3):
    """Loose fibres that stand in the water above torn tissue, per mm."""
    bank = _bank(s[0], s[1])
    if bank[1] < 0.01:
        return 0.0
    high = s[2] - bank[0]
    tall = (0.15 + 0.75 * _ramp(-0.2, 0.5, _noise(s * 0.55))) * _ramp(
        0.0, 0.35, bank[1]
    )
    if high < 0.0 or high > tall:
        return 0.0
    q = _drift(s)
    a = 1.0 - wp.abs(_noise(wp.cw_mul(q, wp.vec3(2.7, 0.8, 1.9))))
    b = 1.0 - wp.abs(
        _noise(wp.cw_mul(q, wp.vec3(2.3, 0.7, 2.6)) + wp.vec3(0.0, 0.0, 17.0))
    )
    fade = 1.0 - high / tall
    return 14.0 * fade * wp.pow(a, 12.0) * wp.pow(b, 6.0)
