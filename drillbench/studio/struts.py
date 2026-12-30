"""The net of struts inside spongy bone, one for the picture and the cut.

A fixed random foam fills space. A specimen takes a piece of it, so that what
an endoscope shows is what the burr meets. The course of the struts is not that
of a person. Their thickness, their spacing and the share of bone are those of
the cutting model.
"""

from functools import lru_cache

import numpy as np

from ..engine import wp
from .population import Population

# No gradients are needed here. Without them, and with loops kept as loops, the
# first use after an installation waits seconds for its kernel, not a minute.
wp.set_module_options({"enable_backward": False, "max_unroll": 0})

STRUT_MM = Population().law.thickness_mm
PITCH_MM = 1.34  # of the foam cells, so that struts and plates fill 24 % of a cut
PLATES = 0.26  # share of the walls between two cells that are filled
THIN_MM, THIN_PITCH_MM = 0.50 * STRUT_MM, 0.86  # cross struts between the main ones
JITTER = 0.92
PLACES = 32  # pieces of the foam that a specimen can take
STEP_MM = np.array([29.0, 17.0, 11.0])  # from one piece to the next
BLOCK_MM = (4.0, 5.0)  # half width and half length of the lamina coupon
FINE_MM = 0.0625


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


def piece(lamina):
    """Where the struts of a specimen lie in the foam, and how far their surface
    is moved outward there. An even mixture keeps the foam as it is."""
    if lamina.net is None:
        return (0.0, 0.0, 0.0), 0.0
    return tuple(map(float, lamina.net * STEP_MM)), swell_mm(lamina)


def _covered(gap, width):
    """Share of a small cube inside a strut whose surface is `gap` away."""
    return np.clip(0.5 - gap / width, 0.0, 1.0)


@lru_cache(maxsize=32)
def swell_mm(lamina):
    """How far the surface of every strut moves outward, so that the block holds
    its share of bone. A strut gets thicker by twice this."""
    edge = lamina.shell + lamina.transition
    ends = [(-BLOCK_MM[0], BLOCK_MM[0]), (-BLOCK_MM[1], BLOCK_MM[1])]
    ends.append((edge - lamina.thickness, -edge))
    axes = [
        np.linspace(a, b, max(2, round((b - a) / FINE_MM)), endpoint=False)
        for a, b in ends
    ]
    axes = [q + 0.5 * (b - a) / len(q) for q, (a, b) in zip(axes, ends, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    gap = struts(points + lamina.net * STEP_MM, device="cpu").astype(float)
    low, high = -0.2, 0.2
    for _ in range(40):
        middle = 0.5 * (low + high)
        if _covered(gap - middle, FINE_MM).mean() < lamina.fraction:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def mineral(lamina, axes, thickness, cortex):
    """Share of bone in each cell of a coupon grid, from many points per cell.

    `axes` are cell centres in mm from the outer face, `thickness` is that of the
    grid. The struts fade into the dense shell over the transition, as they do in
    the picture. This runs on the processor, so that a force never depends on the
    graphics card.
    """
    h = float(axes[0][1] - axes[0][0])
    n = max(2, round(h / FINE_MM))
    inner = ((np.arange(n) + 0.5) / n - 0.5) * h
    x, y, z = (np.asarray(a, float)[:, None] + inner for a in axes)
    depth = np.minimum(-z, thickness + z)
    inside = np.clip((depth - lamina.shell) / lamina.transition, 0.0, 1.0)
    inside *= inside * (3.0 - 2.0 * inside)
    share = np.full((len(x), len(y), len(z)), float(cortex))
    place, swell = piece(lamina)
    for k in np.flatnonzero(inside.any(axis=1)):
        grid = np.meshgrid(x.ravel(), y.ravel(), z[k], indexing="ij")
        gap = struts(np.stack(grid, axis=-1).reshape(-1, 3) + place, device="cpu")
        bone = _covered(gap - swell, h / n).reshape(len(x), n, len(y), n, n)
        mixed = cortex + inside[k] * (bone - cortex)
        share[:, :, k] = mixed.mean(axis=(1, 3, 4))
    return np.clip(share, 0.0, 1.0)
