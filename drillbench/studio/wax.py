"""Mechanical seal on oriented bone faces, independent of ports and bleeding.

Coordinates use the fluid box in mm. No coordinates are inferred from the
lesion. The caller supplies an actual contact on the remaining solid.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

US = 1_000_000


def _ticks(seconds):
    if not math.isfinite(seconds) or seconds * US < 1 or seconds * US >= 2**62:
        raise ValueError("Expected a positive interval on the chamber clock")
    return round(seconds * US)


@dataclass(frozen=True, slots=True)
class Wax:
    """Assumptions, not measured wax properties. Hold is at full thickness."""

    radius_mm: float = 0.75
    max_mm: float = 0.2
    dwell_s: float = 0.3
    hold_mmhg: float = 40.0

    def __post_init__(self):
        if not all(
            math.isfinite(v) and v > 0
            for v in (self.radius_mm, self.max_mm, self.dwell_s, self.hold_mmhg)
        ):
            raise ValueError("Expected positive finite film parameters")


@dataclass(frozen=True, slots=True)
class Face:
    """One solid voxel and its outward normal in ±1 (x), ±2 (y), ±3 (z)."""

    cell: tuple[int, int, int]
    side: int

    def __post_init__(self):
        if (
            not isinstance(self.cell, tuple)
            or len(self.cell) != 3
            or not all(isinstance(x, (int, np.integer)) and x >= 0 for x in self.cell)
            or not isinstance(self.side, (int, np.integer))
            or not 1 <= abs(self.side) <= 3
        ):
            raise ValueError("Invalid oriented solid face")

    @property
    def axis(self):
        return abs(self.side) - 1

    def center(self, box):
        p = box.lower + (np.asarray(self.cell) - 0.5) * box.pitch
        p[self.axis] += math.copysign(0.5 * box.pitch, self.side)
        return p

    @property
    def port(self):
        """The MAC address belongs to the lower of the two neighbours."""
        q = list(self.cell)
        if self.side < 0:
            q[self.axis] -= 1
        return (*q, self.axis)


@lru_cache(maxsize=8192)
def _face(cell, side):
    return Face(cell, side)


def _surface(stock, pos, r, faces):
    """Oriented squares exposed to void, with no information on material."""
    if faces is not None:
        keys = tuple(dict.fromkeys(faces))
        if not all(isinstance(q, Face) for q in keys):
            raise TypeError("Expected geometric face candidates")
        cells = np.array([q.cell for q in keys], dtype=int).reshape(-1, 3)
        sides = np.array([q.side for q in keys], dtype=int)
        if ((cells < 1) | (cells >= np.array(stock.shape) - 1)).any():
            raise ValueError("Expected interior faces")
        other = cells.copy()
        other[np.arange(len(cells)), abs(sides) - 1] += np.sign(sides)
        ok = stock[tuple(cells.T)] & ~stock[tuple(other.T)]
        return cells[ok], sides[ok]

    lo = np.maximum(np.ceil(pos - r - 0.5), 1).astype(int)
    hi = np.minimum(np.floor(pos + r + 0.5) + 1, np.array(stock.shape) - 1).astype(int)
    if (lo >= hi).any():
        return np.empty((0, 3), int), np.empty(0, int)
    region = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    local = stock[region]
    cells = []
    sides = []
    for d in range(3):
        for step in (-1, 1):
            outside = list(region)
            outside[d] = slice(lo[d] + step, hi[d] + step)
            coords = np.argwhere(local & ~stock[tuple(outside)])
            cells.append(coords + lo)
            sides.append(np.full(len(coords), step * (d + 1), dtype=int))
    return np.concatenate(cells), np.concatenate(sides)


class Film:
    """Sparse patches keyed by material, so changing a tool pose never erases wax.

    A patch stores thickness as deposited microseconds (capped at dwell)
    and a separate clock for uninterrupted contact. Integer ticks avoid
    flipping a break at exact equality when a press spans multiple steps.
    Sample pitch is 1/96 mm on both 1/3 and 1/6 mm fluid grids.
    """

    def __init__(self, box, wax=Wax()):
        self.box = box
        self.wax = wax
        self._full = _ticks(wax.dwell_s)
        n = max(1, round(box.pitch * 96))
        self._offset = ((np.arange(n) + 0.5) / n - 0.5) * box.pitch
        self._patches = {}
        self._packed_version = -1
        self.version = 0

    def copy(self):
        other = Film(self.box, self.wax)
        other._patches = {face: data.copy() for face, data in self._patches.items()}
        other.version = self.version
        return other

    @property
    def faces(self):
        return tuple(self._patches)

    def _blank(self):
        n = len(self._offset)
        return np.zeros((2, n, n), np.int64)

    def thickness_mm(self, face):
        a = self._patches[face][0] if face in self._patches else self._blank()[0]
        return self.wax.max_mm * (a / self._full)

    def contact_s(self, face):
        t = self._patches[face][1] if face in self._patches else self._blank()[1]
        return t / US

    def open_fraction(self, face):
        if face not in self._patches:
            return 1.0
        a = self._patches[face][0]
        return 1 - np.count_nonzero(a) / a.size

    @property
    def volume_mm3(self):
        return (
            math.fsum(a.mean() for a, _ in self._patches.values())
            * self.box.pitch**2
            * self.wax.max_mm
            / self._full
        )

    def cover(self, points_mm, normals):
        """Display-only thickness (mm) on a smoothed surface, shape (..., 3).

        Use distance to the finite square, not its centre or infinite plane.
        Project onto the nearest matching face before looking for a local hole.
        """
        points = np.asarray(points_mm, dtype=float)
        if points.shape[-1:] != (3,):
            raise ValueError("Expected xyz surface samples")
        normals = np.asarray(normals, float)
        if normals.shape[-1:] != (3,):
            raise ValueError("Expected xyz normals")
        directions = np.broadcast_to(normals, points.shape)
        if not np.isfinite(points).all() or not np.isfinite(directions).all():
            raise ValueError("Expected finite surface geometry")
        out = np.zeros(points.shape[:-1])
        if not self._patches or not out.size:
            return out
        # Cull the remote mesh once. The sparse face list usually occupies
        # only a few mm of the field. Never build a vertex-by-face matrix.
        faces = sorted(self.faces, key=lambda q: (q.cell, q.side))
        centers = np.array([q.center(self.box) for q in faces])
        h = self.box.pitch
        xyz = points.reshape(-1, 3)
        sel = np.flatnonzero(
            (
                (xyz >= centers.min(axis=0) - 1.5 * h)
                & (xyz <= centers.max(axis=0) + 1.5 * h)
            ).all(axis=1)
        )
        if not len(sel):
            return out
        x = xyz[sel]
        n = directions.reshape(-1, 3)[sel]
        best = np.full(len(sel), np.inf)
        facing = np.zeros(len(sel))
        size = len(self._offset)
        for q, c in zip(faces, centers, strict=True):
            d = q.axis
            u, v = [i for i in range(3) if i != d]
            a = x[:, u] - c[u]
            b = x[:, v] - c[v]
            r2 = (
                (x[:, d] - c[d]) ** 2
                + np.maximum(abs(a) - 0.5 * h, 0) ** 2
                + np.maximum(abs(b) - 0.5 * h, 0) ** 2
            )
            cos = n[:, d] if q.side > 0 else -n[:, d]
            # Ties at seams favour the best aligned face, then stable order.
            take = (
                (cos > 0)
                & (r2 <= h * h + 1.0e-14)
                & (
                    (r2 < best - 1.0e-14)
                    | ((abs(r2 - best) <= 1.0e-14) & (cos > facing))
                )
            )
            if not take.any():
                continue
            best[take] = r2[take]
            facing[take] = cos[take]
            i = np.clip((a[take] / h + 0.5) * size, 0, size - 1).astype(int)
            j = np.clip((b[take] / h + 0.5) * size, 0, size - 1).astype(int)
            out.flat[sel[take]] = self.wax.max_mm * (
                self._patches[q][0, i, j] / self._full
            )
        return out

    def _check(self, stock):
        if stock.shape != self.box.shape or stock.dtype != np.bool_:
            raise ValueError("Expected a boolean solid mask on the fluid grid")

    def recut(self, stock):
        """Only removal of this solid cell takes its film away."""
        self._check(stock)
        for face in self.faces:
            if not stock[face.cell]:
                del self._patches[face]
                self.version += 1

    def _footprint(self, stock, face, p):
        """Flood through edge neighbours on this plane only, never across a gap."""
        h = self.box.pitch
        axis = face.axis
        u, v = [d for d in range(3) if d != axis]
        scale = 1e-9
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Invalid contact point")
        gap = abs(p - face.center(self.box))
        if gap[axis] > scale or max(gap) > h * 0.5 + scale:
            raise ValueError("Contact point is not on the stated face")
        todo = [face.cell]
        seen = set()
        while todo:
            cell = todo.pop()
            if cell in seen:
                continue
            seen.add(cell)
            if any(not 0 < c < m - 1 for c, m in zip(cell, stock.shape)):
                continue
            outer = list(cell)
            outer[axis] += 1 if face.side > 0 else -1
            if not stock[cell] or stock[tuple(outer)]:
                continue
            q = Face(cell, face.side)
            center = q.center(self.box) - p
            r2 = (self._offset[:, None] + center[u]) ** 2 + (
                self._offset + center[v]
            ) ** 2
            covered = r2 <= self.wax.radius_mm**2
            if not covered.any():
                continue
            yield q, covered
            for d in (u, v):
                for sign in (-1, 1):
                    neighbour = list(cell)
                    neighbour[d] += sign
                    todo.append(tuple(neighbour))

    def press(self, stock, face, point_mm, dt_s):
        """Deposit only where the tip actually touches. Existing layers add to the cap."""
        self._check(stock)
        ticks = _ticks(dt_s)
        footprint = dict(self._footprint(stock, face, np.asarray(point_mm, float)))
        if face not in footprint:
            raise ValueError("Contact requires an exposed solid face")
        self.recut(stock)
        for q, (_, clock) in self._patches.items():
            if q not in footprint:
                clock.fill(0)
        for q, mask in footprint.items():
            if q not in self._patches:
                self._patches[q] = self._blank()
            a, clock = self._patches[q]
            clock[~mask] = 0
            clock[mask] += ticks
            a[mask] = np.minimum(self._full, a[mask] + ticks)
        self.version += 1

    def smear(self, stock, center_mm, radius_mm, dt_s, faces=None):
        """Deposit from a ball held at this pose for dt_s, in fluid coordinates.

        Optional faces are geometric candidates only. Exposure is checked
        against current stock even if the candidates predate a new cut.
        """
        self._check(stock)
        ticks = _ticks(dt_s)
        center = np.asarray(center_mm, float)
        if (
            center.shape != (3,)
            or not np.isfinite(center).all()
            or not math.isfinite(radius_mm)
            or radius_mm <= 0
        ):
            raise ValueError("Expected a finite burr centre and a positive radius")
        h = self.box.pitch
        reach = radius_mm + self.wax.max_mm
        pos = (center - self.box.lower) / h + 0.5
        cells, sides = _surface(stock, pos, reach / h, faces)
        self.recut(stock)
        if not len(sides):
            self.lift()
            return
        axis = abs(sides) - 1
        i = np.arange(len(axis))
        gap = (cells - pos) * h
        gap[i, axis] += np.sign(sides) * (0.5 * h)
        normal = gap[i, axis]
        # Select the facing side, then bound the squared tangential radius
        # left on this face. Voxel corners inside the sphere have zero gap.
        u = gap[i, (axis == 0).astype(int)]
        v = gap[i, 2 - (axis == 2).astype(int)]
        r2 = reach**2 - normal**2
        keep = (sides * normal < 0) & (
            r2
            >= np.maximum(abs(u) - 0.5 * h, 0) ** 2
            + np.maximum(abs(v) - 0.5 * h, 0) ** 2
        )
        x = (u[keep, None] + self._offset) ** 2
        y = (v[keep, None] + self._offset) ** 2
        inside = x[:, :, None] + y[:, None, :] <= r2[keep, None, None]
        active = inside.any(axis=(1, 2))
        keys = [
            _face(tuple(cell), side)
            for cell, side in zip(
                cells[keep][active].tolist(), sides[keep][active].tolist(), strict=True
            )
        ]
        self._deposit(keys, inside[active], ticks)

    def _deposit(self, keys, mask, ticks):
        # Keep the sparse patches as views of two packed banks. A single
        # update then handles every subcell of every touched face. Rebuild
        # on a cut, burst or manual press, never cache the contact geometry.
        new = [q for q in keys if q not in self._patches]
        used = len(self._patches) + len(new)
        if not used:
            return
        if self._packed_version != self.version or used > self._bank.shape[1]:
            n = len(self._offset)
            self._bank = np.zeros((2, used + used // 2, n, n), np.int64)
            self._index = {}
            for j, (q, data) in enumerate(self._patches.items()):
                self._bank[:, j] = data
                self._patches[q] = self._bank[:, j]
                self._index[q] = j
        for q in new:
            j = len(self._patches)
            self._index[q] = j
            self._patches[q] = self._bank[:, j]
        amount, clock = self._bank[:, :used]
        footprint = np.zeros(amount.shape, bool)
        footprint[[self._index[q] for q in keys]] = mask
        clock += ticks
        clock *= footprint
        np.add(amount, ticks, out=amount, where=footprint)
        np.minimum(amount, self._full, out=amount)
        self.version += 1
        self._packed_version = self.version

    def lift(self):
        for _, clock in self._patches.values():
            clock.fill(0)

    def load(self, delta_mmhg, *, exposed=None):
        """Burst unsupported patches, returning area reopened in mm².

        A fresh press is required to close a burst patch. The local load is
        source pressure minus chamber pressure, clipped to zero by the caller.
        """
        if not math.isfinite(delta_mmhg) or delta_mmhg < 0:
            raise ValueError("Expected nonnegative outward head")
        exposed = self.faces if exposed is None else tuple(exposed)
        broken = 0
        for q in exposed:
            if q not in self._patches:
                continue
            a, clock = self._patches[q]
            hold = self.wax.hold_mmhg * (a / self._full)
            hit = (clock == 0) & (a > 0) & (delta_mmhg > hold)
            if hit.any():
                broken += int(np.count_nonzero(hit))
                a[hit] = 0
                if not a.any():
                    del self._patches[q]
        if broken:
            self.version += 1
        return broken * (self.box.pitch / len(self._offset)) ** 2
