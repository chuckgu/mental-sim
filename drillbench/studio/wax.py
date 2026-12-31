"""Mechanical seal on oriented bone faces, independent of ports and bleeding.

Coordinates use the fluid box in mm. No coordinates are inferred from the
lesion. The caller supplies an actual contact on the remaining solid.
"""

from dataclasses import dataclass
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
