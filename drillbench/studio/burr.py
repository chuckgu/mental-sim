"""Shape of a round fluted burr in the Studio views. Display only.

The cutting model uses the full sphere and the number of edges. The depth and
the twist of the flutes are drawn from the general form of round carbide
burrs. They are assumptions and enter no force, flow or visibility result.
"""

from functools import lru_cache
import math

import numpy as np

from ..transfer.scene import part

FLUTED = 95  # an ordinary bright metal for the endoscope, not the stone of 91
STILL_RPM = 1000.0  # above this one exposure smears a flute into the next
DEPTH = 0.23  # gullet depth over radius
TWIST = 1.05  # radians of twist per radian from tip to neck, 46 degrees at the belt
LAND = 0.15  # share of a pitch on the narrow flat behind an edge
RAKE = 0.94  # from here a nearly radial face climbs to the next edge


def relief(s):
    """Drop below the swept sphere, 0 at an edge and 1 at the gullet floor.

    s is the distance behind an edge in pitches, against the rotation: a
    narrow land, a hollow ground flute, then the rake face of the next tooth.
    """
    s = np.asarray(s, float)
    hollow = 0.1 + 0.9 * np.sin((s - LAND) / (RAKE - LAND) * math.pi / 2)
    return np.where(
        s <= LAND, 0.1 * s / LAND, np.where(s <= RAKE, hollow, (1 - s) / (1 - RAKE))
    )


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@lru_cache(maxsize=4)
def fluted(radius, edges, neck, *, rows=44):
    """Ball of a fluted burr, tip along +z and shank along -z.

    Land, flute and rake have their own vertices, so that their borders stay
    sharp when shaded. The tool turns from +x to +y, clockwise seen from the
    hand piece, and its right-hand flutes carry chips towards the shank.
    """
    if not 0.0 < neck < radius < math.inf or not 2 <= edges <= 64:
        raise ValueError("Invalid burr")
    polar = np.linspace(0.0, math.pi, rows + 1)
    pitch = math.tau / edges
    # The flutes run out at the tip, and before the shank so that it joins a
    # round neck.
    end = math.pi - math.asin(neck / radius)
    points, faces, start = [], [], 0
    for a, b, n in ((0.0, LAND, 3), (LAND, RAKE, 11), (RAKE, 1.0, 2)):
        theta, behind = np.meshgrid(polar, np.linspace(a, b, n + 1), indexing="ij")
        fade = np.clip(np.sin(theta) / 0.5, 0.0, 1.0) * smooth((end - theta) / 0.62)
        r = radius * (1.0 - DEPTH * fade * relief(behind))
        w = n + 1
        k = np.arange(rows * w).reshape(rows, w)[:, :-1].ravel()
        strip = np.r_[np.c_[k, k + 1, k + w], np.c_[k + 1, k + w + 1, k + w]]
        for i in range(edges):
            phi = TWIST * (math.pi / 2 - theta) + pitch * (i - behind)
            ring = r * np.sin(theta)
            xyz = (ring * np.cos(phi), ring * np.sin(phi), r * np.cos(theta))
            points.append(np.stack(xyz, axis=-1).reshape(-1, 3))
            faces.append(strip + start)
            start += len(points[-1])
    v, f = np.concatenate(points), np.concatenate(faces)
    # Rows of zero length at the poles give triangles without area.
    a, b, c = (v[f[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return part(v, f[area > 1e-12 * radius**2], FLUTED)
