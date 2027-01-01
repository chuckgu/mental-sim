"""A Kerrison punch that takes the ligament off the sac row by row, in three dimensions.

`punch.py` puts the punch into one cross-section. Here it is 3 mm wide along the spine
and the sac before and behind it holds the wall. A band that ties the midline of the
sac to the ligament is a string that runs round the tip of the footplate by the
shortest way. The ligament gives way: the footplate lifts it, and so does a fold of the
sac that the band draws in between the two. Whatever lies on the footplate when the jaws
close is cut: ligament, band, and the dura if it got there. Units: N, mm, MPa.
"""

from dataclasses import dataclass
import math

import numpy as np

from .punch import WIDE_MM, Punch, outside
from .tube import FIRM, Sac3, Tube

MOVE_MM = 0.05  # of the punch at a time. With twice as much the sac cannot follow.
GIVE = 8  # steps in which it does, at most
ROUGH = 100.0  # as `Sac3.creep`. The force on the punch is then right to some percent.
HOLD_N_MM2 = 0.33  # to lift 1 mm of the ligament along the spine by 1 mm. An estimate.
SOUTH = np.array([0.0, -1.0])


@dataclass(frozen=True)
class Band:
    """Fibres from the midline of the sac up to the underside of the ligament."""

    at_mm: float = 0.0  # along the spine
    wide_mm: float = 1.0
    x_mm: float = 0.0  # of where it hangs, from the midline
    long_mm: float = 1.0
    stiff: float = 1.0  # N/mm for every mm along the spine, not measured
    strong: float = math.inf  # N for every mm along the spine, neither


def _turn(u, v):
    """Clockwise angle from one direction to another."""
    return -math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)


def _tangent(d, radius, side):
    """Direction and length from a point to a round corner that stands `d` away."""
    far = math.hypot(*d)
    long = math.sqrt(max(far * far - radius * radius, 1e-12))
    s = side * radius / max(far, radius)
    c = math.sqrt(max(1 - s * s, 0.0))
    u = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) / max(far, 1e-9)
    return u, long


def taut(hook, end, corners, radius):
    """The shortest way down from the hook to the end, past a plate from the left.

    `corners` are the centres of the two round corners at its tip, one below the other.
    Returns the length, the first and the last direction and the length of the last
    straight part.
    """
    d = end - hook
    long = max(math.hypot(*d), 1e-9)
    best = long, d / long, d / long, long
    if len(corners):
        high, low = corners
        over = end[1] > (high[1] + low[1]) / 2 and end[0] < high[0]
        if over or end[1] >= high[1] + radius:  # the end already lies on the plate
            corners = corners[:0]
    for way in (corners, corners[:1], corners[1:]) if len(corners) else ():
        first, a = _tangent(way[0] - hook, radius, 1)
        last, b = _tangent(end - way[-1], radius, -1)
        ways = [first, *[SOUTH] * (len(way) - 1), last]
        turns = [_turn(u, v) for u, v in zip(ways, ways[1:])]
        if min(turns) > 0:
            long = a + radius * sum(turns) + abs(way[0][1] - way[-1][1]) + b
            if long > best[0]:  # the other ways would cut through a corner
                best = long, first, last, b
    return best


class Opening(Sac3):
    """The sac under a ligament, which is gone on the left up to an edge per slice."""

    def __init__(
        self,
        shape=Tube(),
        seed=0,
        *,
        edge_mm=-6.0,
        thick_mm=4.4,
        punch=Punch(),
        bands=(),
        hold_n_mm2=HOLD_N_MM2,
    ):
        super().__init__(shape, seed)
        self.cut = np.full(self.m, float(edge_mm))
        self.hold = hold_n_mm2 * self.weight
        self.thick, self.punch = thick_mm, punch
        self.firm = 10 * FIRM  # a wedged fold pushes with over 1 N
        self.at = None  # middle of the row, tip and height of the upper face
        self.strings = [
            (i, b)
            for b in bands
            for i in np.flatnonzero(self._within(b.at_mm, b.wide_mm))
        ]

    def _within(self, at, wide):
        """Slices of which the middle lies in this stretch of the spine."""
        hit = np.abs(self.z - at) < wide / 2
        return hit if hit.any() else np.arange(self.m) == np.abs(self.z - at).argmin()

    def slices_of(self, row):
        return np.flatnonzero(self._within(row, self.punch.wide_mm))

    def hooked(self):
        """Strings whose end is still in the ligament."""
        return [(i, b) for i, b in self.strings if self.cut[i] <= b.x_mm]

    # -- energy ----------------------------------------------------------------------
    def _meets(self, flat, rows, low, high, edge):
        """Nodes that sink into a box in these slices: how deep, which way is out."""
        near, y = self.shape.wall_mm / 2, flat[rows]
        low, high = (np.broadcast_to(v, (len(rows), 2)) for v in (low, high))
        hit = ((y > low[:, None] - near) & (y < high[:, None] + near)).all(-1)
        a, j = np.nonzero(hit)
        d, u, bend = outside(y[a, j], low[a], high[a], edge)
        into = d - near
        hit = into < 0
        return rows[a][hit], j[hit], into[hit], u[hit], bend[hit]

    def _metal(self, flat):
        if self.at is None:
            return
        row, tip, top = self.at
        for low, high, edge in self.punch.boxes(tip, top):
            yield self._meets(flat, self.slices_of(row), low, high, edge)

    def _tissue(self, flat, rise):
        roof = self.shape.roof + rise
        low = np.c_[self.cut, roof]
        high = np.c_[np.full(self.m, WIDE_MM), roof + self.thick]
        return self._meets(flat, np.arange(self.m), low, high, 0.3)

    @property
    def held(self):
        """How far the footplate lifts every slice of the ligament."""
        out = np.zeros(self.m)
        if self.at is not None:
            row, tip, top = self.at
            i = self.slices_of(row)
            out[i] = np.where(tip > self.cut[i], max(top - self.shape.roof, 0.0), 0.0)
        return out

    def _lifted(self, flat):
        """How far every slice of it is up, in balance with what pushes from below.

        Also what touches it there, the force that is missing or that the footplate
        carries, and how stiff all this is. From below, Newton's steps never overshoot.
        """
        rise = self.held
        while True:
            i, _, into, u, _ = touch = self._tissue(flat, rise)
            k = self.firm * self.rest * self.weight[i]
            stiff = self.hold + np.bincount(i, k * u[:, 1] ** 2, self.m)
            more = np.bincount(i, k * into * u[:, 1], self.m) - self.hold * rise
            if (more < 1e-9 * stiff).all():
                return rise, touch, more, stiff
            rise = rise + np.maximum(more, 0.0) / stiff

    @property
    def rise(self):
        """How far every slice of the ligament is up, mm."""
        return self._lifted(self.wall[..., :2])[0]

    def _around(self, wall, push, block, tie):
        near, flat = self.shape.wall_mm / 2, wall[..., :2]
        e = self._plane(wall[..., 1] - near, 1.0, push, block)
        rise, touch, _, stiff = self._lifted(flat)
        e += 0.5 * (self.hold * rise**2).sum()
        for a in np.flatnonzero(rise > self.held):  # it moves along with the sac
            b = touch[0] == a
            u = touch[3][b]
            h = self.firm * self.rest * self.weight[a] * u[:, 1:] * u
            at = self.node[a, touch[1][b]][:, None] + np.arange(2)
            tie(at.ravel(), h.ravel(), -1 / stiff[a])
        for i, j, into, u, bend in (touch, *self._metal(flat)):
            k = self.firm * self.rest * self.weight[i]
            e += 0.5 * (k * into**2).sum()
            push(self.node[i, j], (k * into)[:, None] * u)
            uu = u[:, :, None] * u[:, None, :]
            turn = (into * bend)[:, None, None] * (np.eye(2) - uu)
            block(self.node[i, j], k[:, None, None] * (uu + turn))
        for i, b, over, _, last, free in self._pulls(wall):
            k = b.stiff * self.weight[i]
            e += 0.5 * k * over**2
            push(self.node[i, :1], k * over * last[None])
            uu = np.outer(last, last)
            block(self.node[i, :1], (k * (uu + over / free * (np.eye(2) - uu)))[None])
        return e

    def _pulls(self, wall):
        """Every string that is taut: slice, band, by how much, and its directions."""
        corners, rows = None, ()
        if self.at is not None:
            row, tip, top = self.at
            p = self.punch
            r, x = p.edge_mm, tip - p.edge_mm
            corners = np.array([[x, top - r], [x, top - p.plate_mm + r]])
            rows = self.slices_of(row)
        held = self.held
        for i, b in self.hooked():
            hook = np.array([b.x_mm, self.shape.roof + held[i]])
            way = corners if i in rows else np.zeros((0, 2))
            end, radius = wall[i, 0, :2], self.punch.edge_mm
            long, first, last, free = taut(hook, end, way, radius)
            if long > b.long_mm:
                yield i, b, long - b.long_mm, first, last, free

    # -- the punch --------------------------------------------------------------------
    @property
    def load(self):
        """What the sac and the bands do to the punch: force across and up, N."""
        wall, total = self.wall, np.zeros(2)
        for i, _, into, u, _ in self._metal(wall[..., :2]):
            total += (self.firm * self.rest * self.weight[i] * into) @ u
        for i, b, over, first, last, _ in self._pulls(wall):
            total += b.stiff * self.weight[i] * over * (last - first)
        return total

    @property
    def lid(self):
        """And how hard the ligament presses down on the footplate that lifts it, N.

        With its own resistance and with what hangs on it, less what the sac carries.
        """
        up, wall = self.held > 0, self.wall
        force = -np.minimum(self._lifted(wall[..., :2])[2], 0.0)[up].sum()
        for i, b, over, first, _, _ in self._pulls(wall):
            if up[i]:
                force -= b.stiff * self.weight[i] * over * first[1]
        return float(force)

    @property
    def tension(self):
        """Of all bands together, N."""
        pulls = self._pulls(self.wall)
        return sum(b.stiff * self.weight[i] * over for i, b, over, *_ in pulls)

    def limit(self, row):
        """How far the tip goes in this row before the shaft meets the ligament."""
        edge = self.cut[self.slices_of(row)].min()
        return edge + self.punch.bite_mm + self.punch.rim_mm

    def move(self, tip, top, give=GIVE):
        """Bring the punch here in a straight line. The sac gives way slowly."""
        row, *start = self.at
        start, end = np.array(start), np.array([tip, top], float)
        count = max(1, math.ceil(np.abs(end - start).max() / MOVE_MM - 1e-9))
        self.steps = 0
        for k in range(1, count + 1):
            self.at = (row, *(start + (end - start) * k / count))
            self.creep(self.head_cm, give, ROUGH)
        return self

    def enter(self, row, below_mm=0.0):
        """Lower the footplate beside the edge of the ligament in this row."""
        x = self.cut[self.slices_of(row)].min() - 0.3
        self.at = row, x, self.shape.roof + self.thick
        return self.move(x, self.shape.roof - below_mm)

    @property
    def pull(self):
        """The hardest pull of a band on the dura, N for every mm along the spine."""
        return max(
            (b.stiff * over for _, b, over, *_ in self._pulls(self.wall)), default=0.0
        )

    def snap(self):
        """Strings that are pulled apart. They are gone afterwards."""
        over = [
            (i, b)
            for i, b, over, *_ in self._pulls(self.wall)
            if b.stiff * over > b.strong
        ]
        self.strings = [x for x in self.strings if x not in over]
        return over

    def jaws(self, samples=8):
        """Dura on the footplate where the jaws close: mm in every slice under them."""
        row, tip, top = self.at
        a = self.wall[self.slices_of(row)][..., :2]
        b = np.roll(a, -1, axis=1)
        t = (np.arange(samples) + 0.5) / samples
        q = a[:, :, None] + t[:, None] * (b - a)[:, :, None]
        right = tip - self.punch.rim_mm
        on = (q[..., 0] > right - self.punch.bite_mm) & (q[..., 0] < right)
        on &= q[..., 1] > top
        return (on.mean(-1) * np.hypot(*np.moveaxis(b - a, -1, 0))).sum(1)

    def close(self):
        """The jaws close and take the ligament with them. Returns the cut bands."""
        row, tip, _ = self.at
        before = self.hooked()
        i = self.slices_of(row)
        self.cut[i] = np.maximum(self.cut[i], tip - self.punch.rim_mm)
        left = self.hooked()
        return [x for x in before if x not in left]
