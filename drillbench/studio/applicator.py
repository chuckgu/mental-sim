"""Continuous contact of a 2 mm OD vertical wax applicator with solid voxels.

The tool reference is the centre of the lower hemisphere. The cylinder
extends in +z. No information about bleeding or prior coating is used.
"""

import numpy as np

from .wax import Face

RADIUS_MM = 1.0
EPS = 1.0e-10


def _columns(stock, b, p, q):
    """Only the roof of each column affects the first contact of an upward ray."""
    x, y, _ = b.xyz
    r = RADIUS_MM + b.pitch / 2 + EPS
    i, j = np.nonzero(
        (x[:, :, 0] >= min(p[0], q[0]) - r)
        & (x[:, :, 0] <= max(p[0], q[0]) + r)
        & (y[:, :, 0] >= min(p[1], q[1]) - r)
        & (y[:, :, 0] <= max(p[1], q[1]) + r)
    )
    z = stock[i, j, ::-1]
    keep = z.any(axis=1)
    k = stock.shape[2] - 1 - z[keep].argmax(axis=1)
    cells = np.column_stack((i[keep], j[keep], k))
    high = b.lower + cells * b.pitch
    low = high - b.pitch
    low[:, 2] = -np.inf
    return cells, low, high


def _first(p, v, lo, hi):
    """Earliest entry into a column dilated by a ball, including edge arcs.

    Split the path at coordinate-plane crossings. On each interval, distance
    squared minus radius squared is a*t²+2*b*t+c in local segment time.
    """
    cuts = [np.zeros(len(lo)), np.ones(len(lo))]
    for d in range(3):
        if v[d]:
            if d != 2:
                cuts.append((lo[:, d] - p[d]) / v[d])
            cuts.append((hi[:, d] - p[d]) / v[d])
    t = np.sort(np.clip(np.column_stack(cuts), 0, 1), axis=1)
    width = np.diff(t)
    left = t[:, :-1]
    at = p + left[..., None] * v
    mid = at + 0.5 * width[..., None] * v
    lo, hi = lo[:, None, :], hi[:, None, :]
    offset = at - np.clip(at, lo, hi)
    speed = v * ((mid < lo) | (mid > hi))
    a = np.sum(speed * speed, axis=2)
    b = np.sum(speed * offset, axis=2)
    c = np.sum(offset * offset, axis=2) - RADIUS_MM**2
    if (c[:, 0] < -EPS).any():
        return None
    c[abs(c) < EPS] = 0
    det = b * b - a * c
    # det/a is the squared radial overlap at the quadratic's minimum.
    # A tangent at a voxel seam must not stop a slide along a flat wall.
    candidates = (width > 0) & (b < 0) & (c >= 0) & (det > EPS * a)
    root = np.full_like(b, np.inf)
    np.divide(c, np.sqrt(np.maximum(det, 0)) - b, out=root, where=candidates)
    return float(np.min(left + root, where=root <= width + EPS, initial=1.0))


def meet(stock, box, start_mm, goal_mm):
    """Return (accepted centre, Face, contact point) in fluid-box mm.

    Free motion reaches the goal with two None values. A shaft-only hit stops
    the centre early but cannot paint. A stationary tip can maintain contact.
    """
    if stock.shape != box.shape or stock.dtype != np.bool_:
        raise ValueError("Expected a boolean solid mask on the fluid grid")
    p, q = np.asarray(start_mm, float), np.asarray(goal_mm, float)
    if (
        p.shape != (3,)
        or q.shape != (3,)
        or not (np.isfinite(p).all() and np.isfinite(q).all())
    ):
        raise ValueError("Expected finite xyz tool centres")
    v = q - p
    cells, lo, hi = _columns(stock, box, p, q)
    t = _first(p, v, lo, hi)
    if t is None:
        # No physically valid starting pose. Do not push through or deposit.
        return tuple(map(float, p)), None, None
    at = p + t * v if t < 1 else q
    center = tuple(map(float, at))
    closest = np.clip(at, lo, hi)
    normals = at - closest
    touched = abs(np.sum(normals**2, axis=1) - RADIUS_MM**2) < EPS
    z = box.xyz[2].ravel()
    matches = []
    for n in np.flatnonzero(touched):
        i, j, k = cells[n]
        point = closest[n]
        # A column can have an overhang. There must be real stock at the
        # contact height of the tip, even for a simultaneous shaft contact.
        near = stock[i, j] & (abs(z - point[2]) <= box.pitch * 0.5 + EPS)
        if not near.any():
            continue
        k = int(np.flatnonzero(near)[-1])
        closing = -float(normals[n] @ v)
        if closing < -EPS or (t < 1 - EPS and closing <= EPS):
            continue
        for d in np.flatnonzero(abs(normals[n]) > EPS):
            side = 1 if normals[n, d] > 0 else -1
            cell = (int(i), int(j), k)
            outside = list(cell)
            outside[d] += side
            if 0 <= outside[d] < stock.shape[d] and stock[tuple(outside)]:
                continue
            # Prefer a normal opposing the motion, then the dominant face
            # normal and a stable x/y/z tie-break at edges and corners.
            priority = (-closing, -abs(normals[n, d]), -abs(v[d]), int(d), cell)
            matches.append(
                (priority, Face(cell, side * int(d + 1)), tuple(map(float, point)))
            )
    if not matches:
        return center, None, None
    _, face, point = min(matches, key=lambda hit: hit[0])
    return center, face, point
