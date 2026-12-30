"""Display data for the cut plane and synthetic transport view, in RSP mm.

This module only reads solver state. Plane textures are pixel-centred, in
ascending X, then ascending Z, matching the unflipped WebGL UV coordinates.
"""

from base64 import b64encode

import numpy as np

from ..atlas.network import DX, ORIGIN
from ..atlas.scans import ZERO
from ..atlas.section import plane_at
from ..spine.anatomy import LO, STEP


def packed(values, dtype):
    return b64encode(np.ascontiguousarray(values, dtype=dtype)).decode("ascii")


def plane_texture(plane, origin, step, dtype):
    return dict(
        width=plane.shape[0],
        height=plane.shape[1],
        origin_mm=origin[[0, 2]].tolist(),
        step_mm=step,
        pixels=packed(plane.T, dtype),
    )


def attenuation(bone, y):
    """8-bit display window of the bone neighbourhood, never the raw volume."""
    ct = plane_at(bone.hu, y, -ZERO[1], 1)
    near = plane_at(bone.labels, y, -ZERO[1], 1) > 0
    window = np.rint(np.clip((ct + 100.0) * (255.0 / 1300.0), 0, 255))
    window[~near] = 0
    return plane_texture(window, -ZERO, 1, "u1")


def targets(b, stock):
    """Grid sample centres and their actual uncut/removed bit in stock order."""
    coords = np.argwhere(b.goal)
    if (coords > 255).any():
        raise ValueError("Goal indices exceed display format")
    live = stock[b.goal] >= 0.5
    return dict(
        origin_mm=LO.tolist(),
        step_mm=STEP,
        ijk_live=packed(np.column_stack((coords, live)), "u1"),
    )


def fields(w):
    y = float(w.arm.tip[1])
    n = w.network
    particles = n.flow.parcels
    heat = None
    if n.peak:
        h = plane_at(n.temp, y, ORIGIN[1], DX)
        heat = plane_texture(h, ORIGIN, DX, "<f4")
    return dict(
        y_mm=y,
        ct=attenuation(w.bone, y),
        goal=targets(w.bone, w.stock.field),
        heat=heat,
        flow_au_s=n.rate,
        edges=n.edges,
        vessels=np.column_stack((n.xyz, n.broken, n.sealed, n.pressure)).tolist(),
        xyz_mass_kind_radius=packed(particles[:, [0, 1, 2, 7, 8, 9]], "<f4"),
    )
