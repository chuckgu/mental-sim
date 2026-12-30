"""A moving axial CT reformat with the simulated state overlaid, in RGB."""

import cv2 as cv
import numpy as np

from ..spine.anatomy import HI, LO, STEP
from .env import TOOLS
from .network import DX, ORIGIN
from .scans import ZERO

SIZE = 640
S = 18
X = -5.0
Z = 28.0
U, V = np.meshgrid(np.arange(SIZE), np.arange(SIZE))
SX = (U - 320) / S + X
SZ = Z - (V - 320) / S
COLORS = {71: (203, 99, 83), 63: (187, 167, 85), 50: (99, 164, 206), 53: (255, 197, 88)}


def pixel(x, z):
    return round(320 + (x - X) * S), round(320 - (z - Z) * S)


def plane_at(field, y, y0, unit):
    """Interpolate an XZ plane at the physical superior coordinate, no wrapping."""
    pos = (y - y0) / unit
    if not 0 <= pos <= field.shape[1] - 1:
        return np.zeros(field.shape[::2], dtype="f")
    lo = int(pos)
    mix = pos - lo
    left = field[:, lo, :].astype("f")
    if not mix:
        return left
    return left + (field[:, lo+1, :] - left) * float(mix)


def sample(field, y, origin, unit, *, linear=False):
    plane = plane_at(field, y, origin[1], unit) if linear else field[:, round((y-origin[1])/unit), :].astype("f")
    return cv.remap(
        plane.T,
        ((SX - origin[0]) / unit).astype("f"),
        ((SZ - origin[2]) / unit).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
    )


def section(e, bias=0, *, axis=None):
    x, y, z = e.arm.tip
    rig=getattr(e,"rig",None)
    if rig:
        bias=rig.bias
        axis=e.measured_axis()
    def read(field, origin, spacing):
        return sample(field, y, origin, spacing, linear=rig is not None)

    raw = read(e.bone.hu, -ZERO, 1)
    gray = np.clip((raw + 170) * 0.18, 10, 225)
    im = np.clip(gray[:, :, None] * [0.92, 1.0, 1.03] + [3, 7, 13], 0, 255).astype("u1")
    stock = read(e.stock.field, LO, STEP)
    base = read(e.bone.initial, LO, STEP)
    context = read(e.bone.src, -ZERO, 1)
    outside = (SX < LO[0]) | (SX > HI[0]) | (SZ < LO[2]) | (SZ > HI[2])
    if rig is not None and not LO[1] <= y <= HI[1]:
        outside = np.ones_like(outside)
    stock[outside] = base[outside] = context[outside]
    live = stock >= 0.5
    im[live] = np.clip(im[live] * [1.19, 1.04, 0.88] + [46, 39, 24], 0, 255)
    im[(base >= 0.5) & ~live] = [9, 27, 40]
    cv.drawContours(
        im,
        cv.findContours(live.astype("u1"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0],
        -1,
        (222, 203, 172),
        1,
        cv.LINE_AA,
    )
    t = e.tissue
    xyz = t.rest + t.u
    slab = t.active & (abs(xyz[:, 1] - y) < 0.36)
    for tag, color in COLORS.items():
        points = xyz[slab & (t.ids == tag)]
        if not len(points):
            continue
        layer = np.zeros_like(live, dtype="u1")
        for pos in points:
            cv.circle(layer, pixel(pos[0], pos[2]), 8, 255, -1)
        layer = cv.GaussianBlur(layer, (13, 13), 3)
        im[layer > 105] = color
        cv.drawContours(
            im,
            cv.findContours((layer > 105).astype("u1"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0],
            -1,
            tuple(int(c * 0.6) for c in color),
            2,
            cv.LINE_AA,
        )
        for pos in points:
            cv.circle(
                im, pixel(pos[0], pos[2]), 1, tuple(int(c * 0.74) for c in color), -1, cv.LINE_AA
            )
    n = e.network
    if n.peak:
        hot = read(n.temp, ORIGIN, DX)
        alpha = np.clip(hot * 0.68, 0, 0.86)[:, :, None]
        im = (im * (1 - alpha) + [253, 91, 38] * alpha).astype("u1")
    # Project all three branches onto the section regardless of Y.
    for i, j in n.edges:
        p, q = [pixel(*n.xyz[k, [0, 2]]) for k in (i, j)]
        color = (247, 79, 95) if n.broken[j] else (142, 50, 74)
        if n.sealed[j] > 0.8:
            color = (112, 81, 65)
        cv.line(im, p, q, color, 4, cv.LINE_AA)
        cv.circle(im, q, 3, color, -1, cv.LINE_AA)
    for value, col in [(e.bone.limit, (255, 171, 85))] + (
        [(e.bone.limit + bias, (111, 242, 223))] if bias else []
    ):
        _, v = pixel(X, value)
        for u in range(233, 408, 14):
            cv.line(im, (u, v), (u + 8, v), col, 2, cv.LINE_AA)
    u, v = pixel(x, z)
    r = round((rig.radius(e.tool) if rig else TOOLS[e.tool])*S)
    w = round(e.record()["shaft_radius"]*S) if rig else round(r*0.65)
    if axis is None:
        cv.rectangle(im, (u - w, -1), (u + w, v), (124, 147, 171), -1)
        cv.rectangle(im, (u - w + 2, -1), (u - w + max(4, w // 2), v), (210, 229, 238), -1)
    else:
        start = int(round(u + v * axis[0] / axis[2])), 0
        cv.line(im, start, (u, v), (124, 147, 171), 2 * w, cv.LINE_AA)
        cv.line(im, (start[0] - w // 2, 0), (u - w // 2, v), (210, 229, 238), w // 2, cv.LINE_AA)
    if e.tool == "blade":
        cv.rectangle(im, (u - 4, v - 14), (u + 4, v + 14), (221, 237, 236), -1)
    else:
        color = (118, 222, 232) if e.tool == "probe" else (193, 214, 226)
        if rig:
            # Orthogonal projection of the physical ellipsoid and its shaft.
            stretch=rig.aspect(e.tool)
            a=round(r*np.sqrt(1.+(stretch*stretch-1.)*(1.-axis[1]**2)))
            angle=float(np.degrees(np.arctan2(-axis[2],axis[0])))
            cv.ellipse(im,(u,v),(a,r),angle,0,360,color,-1,cv.LINE_AA)
            cv.ellipse(im,(u,v),(a,r),angle,0,360,(241,250,255),2,cv.LINE_AA)
        else:
            cv.circle(im, (u, v), r, color, -1, cv.LINE_AA)
            cv.circle(im, (u, v), r, (241, 250, 255), 2, cv.LINE_AA)
        cv.circle(im, (u, v), 3, (34, 74, 98), -1, cv.LINE_AA)
    cv.line(im, (30, 600), (30 + S * 5, 600), (230, 244, 255), 3)
    cv.putText(im, "5 mm", (30, 589), cv.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv.LINE_AA)
    return im
