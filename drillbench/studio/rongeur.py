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
from . import tube
from .tube import FIRM, Sac3, Tube, press

MOVE_MM = 0.1  # of the punch at a time
GIVE = 600  # steps in which the sac comes to rest after that, at most. Ten are usual.
ROUGH = 10.0  # as `Sac3.creep`. The force on the punch is then right to some mN.
HOLD_N_MM2 = 0.33  # to lift 1 mm of the ligament along the spine by 1 mm. An estimate.
POINTS = 4  # of every side of the wall that are kept out of metal and ligament
SHARES = (np.arange(POINTS) + 0.5) / POINTS
SHORT_MM = 0.1  # of free string, or a wall pressed into the tip would be held fast
SOUTH = np.array([0.0, -1.0])
UP = np.array([0.0, 1.0])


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


def _below(u):
    """Clockwise angle from straight down. No string at the tip runs straight up."""
    return math.atan2(-u[0], -u[1])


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
    Returns the length, the first and the last direction and the lengths of the first
    and the last straight part, which are all of it when nothing is in the way.
    """
    d = end - hook
    long = max(math.hypot(*d), 1e-9)
    best = long, d / long, d / long, long, long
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
        # To `_turn` a little over half a turn back is nearly half a turn on.
        if min(turns) > 0 and _below(first) < _below(last):
            long = a + radius * sum(turns) + abs(way[0][1] - way[-1][1]) + b
            if long > best[0]:  # the other ways would cut through a corner
                best = long, first, last, a, b
    return best


def part(a, b, *limits):
    """Which part of every side from `a` to `b` lies beyond these limits: where it
    starts and where it ends, as shares of the side. Nothing if it ends before.

    Each limit is an axis, where it is, and on which side of that (1 or -1).
    """
    start, end = np.zeros(a.shape[:-1]), np.ones(a.shape[:-1])
    for axis, limit, sign in limits:
        p, q = (sign * (v[..., axis] - limit) for v in (a, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            here = p / (p - q)
        start = np.where((p <= 0) & (q > 0), np.maximum(start, here), start)
        end = np.where((p > 0) & (q <= 0), np.minimum(end, here), end)
        end = np.where((p <= 0) & (q <= 0), 0.0, end)
    return start, end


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
        self.strings = [(i, b) for b in bands for i in np.flatnonzero(self._span(b))]

    def _within(self, at, wide):
        """Slices of which the middle lies in this stretch of the spine."""
        hit = np.abs(self.z - at) < wide / 2
        return hit if hit.any() else np.arange(self.m) == np.abs(self.z - at).argmin()

    def slices_of(self, row):
        return np.flatnonzero(self._within(row, self.punch.wide_mm))

    def _span(self, band):
        """How much of a band every slice stands for, mm along the spine."""
        half = self.shape.along_mm / 2
        low = np.maximum(self.z - half, band.at_mm - band.wide_mm / 2)
        high = np.minimum(self.z + half, band.at_mm + band.wide_mm / 2)
        return np.maximum(high - low, 0.0)

    def hooked(self):
        """Strings whose end is still in the ligament."""
        return [(i, b) for i, b in self.strings if self.cut[i] <= b.x_mm]

    # -- energy ----------------------------------------------------------------------
    def _meets(self, flat, rows, low, high, edge):
        """Points of the wall that touch a box in these slices.

        On every side of the wall a few are looked at, so that it slides over a corner
        instead of hopping from node to node. Gives the slice, the side, where on the
        side, how far from the box, which way is out and how this way turns.
        """
        near, y = self.shape.wall_mm / 2, flat[rows]
        low, high = (np.broadcast_to(v, (len(rows), 2)) for v in (low, high))
        side = np.linalg.norm(np.roll(y, -1, axis=1) - y, axis=-1, keepdims=True)
        about = near + tube.SKIN + side  # of where it starts
        on = ((y > low[:, None] - about) & (y < high[:, None] + about)).all(-1)
        a, j = np.nonzero(on)
        a, j, t = np.repeat(a, POINTS), np.repeat(j, POINTS), np.tile(SHARES, len(a))
        here = (1 - t)[:, None] * y[a, j] + t[:, None] * y[a, (j + 1) % self.n]
        d, u, bend = outside(here, low[a], high[a], edge)
        hit = d - near < tube.SKIN
        return tuple(v[hit] for v in (rows[a], j, t, d - near, u, bend))

    def _stiff(self, i):
        """Of one of these points when it is pressed against something, N/mm."""
        return self.firm * self.rest / POINTS * self.weight[i]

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

    def _lifted(self, wall):
        """How far every slice of it is up, in balance with what pushes and pulls there.

        Also what touches it, the strings that pull on it, the force that the footplate
        carries, and how stiff all this is. Newton's steps, between closing bounds.
        """
        flat, held = wall[..., :2], self.held
        rise, low, high = held, held, np.full(self.m, np.inf)
        while True:
            i, _, _, gap, u, _ = touch = self._tissue(flat, rise)
            _, f, k = press(gap, self._stiff(i))
            more = np.bincount(i, f * u[:, 1], self.m) - self.hold * rise
            stiff = self.hold + np.bincount(i, k * u[:, 1] ** 2, self.m)
            pulls = list(self._pulls(wall, rise))
            for (i, _), k, over, first, _, free, _ in pulls:
                more[i] += k * over * first[1]
                stiff[i] += k * (first[1] ** 2 + over / free * (1 - first[1] ** 2))
            off = np.abs(more) > 1e-9 * stiff
            up, down = off & (more > 0), off & (more < 0) & (rise > held)
            if not (up | down).any():
                return rise, touch, pulls, more, stiff
            low, high = np.where(up, rise, low), np.where(down, rise, high)
            new = np.where(up | down, rise + more / stiff, rise)
            out = (up & (new >= high)) | (down & (new <= low))
            rise = np.where(out, (low + np.minimum(high, 1e9)) / 2, new)

    @property
    def rise(self):
        """How far every slice of the ligament is up, mm."""
        return self._lifted(self.wall)[0]

    def _around(self, wall, push, block, tie):
        near, flat, eye = self.shape.wall_mm / 2, wall[..., :2], np.eye(2)
        e = self._plane(wall[..., 1] - near, 1.0, push, block)
        rise, touch, pulls, _, stiff = self._lifted(wall)
        e += 0.5 * (self.hold * rise**2).sum()
        for i, j, t, gap, u, bend in (touch, *self._metal(flat)):
            more, f, k = press(gap, self._stiff(i))
            e += more.sum()
            uu = u[:, :, None] * u[:, None, :]
            v = k[:, None, None] * uu + (f * bend)[:, None, None] * (eye - uu)
            one, two = self.node[i, j], self.node[i, (j + 1) % self.n]
            for at, share in (one, 1 - t), (two, t):
                push(at, (share * f)[:, None] * u)
                block(at, (share * share)[:, None, None] * v)
            high, low = np.maximum(one, two), np.minimum(one, two)
            block(high, ((1 - t) * t)[:, None, None] * v, low)
        # What the ligament feels changes with the wall, and it gives way by so much.
        feels = np.zeros((self.m, self.n, 2))
        i, j, t, gap, u, _ = touch
        h = (press(gap, self._stiff(i))[2] * u[:, 1])[:, None] * u
        np.add.at(feels, (i, j), (1 - t)[:, None] * h)
        np.add.at(feels, (i, (j + 1) % self.n), t[:, None] * h)
        for (i, _), k, over, first, last, start, free in pulls:
            e += 0.5 * k * over**2
            push(self.node[i, :1], k * over * last[None])
            uu = np.outer(last, last)
            turn = over / max(free, SHORT_MM) * (eye - uu)
            block(self.node[i, :1], k * (uu + turn)[None])
            feels[i, 0] += k * first[1] * last
            if start == free:  # all of it turns when one end moves
                feels[i, 0] += k * over / free * (UP - first[1] * first)
        for i in np.flatnonzero((rise > self.held) & feels.any((1, 2))):
            j = np.flatnonzero(feels[i].any(1))
            at = self.node[i, j][:, None] + np.arange(2)
            tie(at.ravel(), feels[i, j].ravel(), -1 / stiff[i])
        return e

    def _pulls(self, wall, rise):
        """Every string that is taut: how stiff it is, by how much it is too long, its
        first and its last direction and the lengths of these two parts."""
        corners, rows = None, ()
        if self.at is not None:
            row, tip, top = self.at
            p = self.punch
            r, x = p.edge_mm, tip - p.edge_mm
            corners = np.array([[x, top - r], [x, top - p.plate_mm + r]])
            rows = self.slices_of(row)
        for i, b in self.hooked():
            hook = np.array([b.x_mm, self.shape.roof + rise[i]])
            way = corners if i in rows else np.zeros((0, 2))
            long, *more = taut(hook, wall[i, 0, :2], way, self.punch.edge_mm)
            if long > b.long_mm:
                yield (i, b), b.stiff * self._span(b)[i], long - b.long_mm, *more

    # -- the punch --------------------------------------------------------------------
    @property
    def squeeze(self):
        """What the sac does to the punch: force across and up, N."""
        total = np.zeros(2)
        for i, _, _, gap, u, _ in self._metal(self.wall[..., :2]):
            total += press(gap, self._stiff(i))[1] @ u
        return total

    @property
    def load(self):
        """And what the sac and the bands do to it together."""
        total = self.squeeze
        for _, k, over, first, last, *_ in self._lifted(self.wall)[2]:
            total = total + k * over * (last - first)
        return total

    @property
    def lid(self):
        """How hard the ligament presses down on the footplate that lifts it, N.

        With its own resistance and with what hangs on it, less what the sac carries.
        """
        more = self._lifted(self.wall)[3]
        return float(-np.minimum(more, 0.0)[self.held > 0].sum())

    @property
    def tension(self):
        """Of all bands together, N."""
        return sum(k * over for _, k, over, *_ in self._lifted(self.wall)[2])

    def limit(self, row):
        """How far the tip goes in this row before the shaft meets the ligament."""
        edge = self.cut[self.slices_of(row)].min()
        return edge + self.punch.bite_mm + self.punch.rim_mm

    def strides(self, tip, top, give=GIVE):
        """Bring the punch here in a straight line. The sac gives way slowly. After
        every stride: is it at rest?"""
        row, *start = self.at
        start, end = np.array(start), np.array([tip, top], float)
        count = max(1, math.ceil(np.abs(end - start).max() / MOVE_MM - 1e-9))
        for k in range(1, count + 1):
            self.at = (row, *(start + (end - start) * k / count))
            yield self.creep(self.head_cm, give, ROUGH)

    def move(self, tip, top, give=GIVE):
        """Bring the punch here, with a sac that comes to rest all the way."""
        if not all(self.strides(tip, top, give)):
            raise RuntimeError("The sac does not come to rest")
        return self

    def enter(self, row, below_mm=0.0):
        """Lower the footplate beside the edge of the ligament in this row."""
        x = self.cut[self.slices_of(row)].min() - 0.3
        self.at = row, x, self.shape.roof + self.thick
        return self.move(x, self.shape.roof - below_mm)

    def _pulled(self):
        """Every string that is taut and its pull, N for every mm along the spine."""
        pulls = self._lifted(self.wall)[2]
        return [(string, string[1].stiff * over) for string, _, over, *_ in pulls]

    @property
    def pull(self):
        """The hardest pull of a band on the dura, N for every mm along the spine."""
        return max((pull for _, pull in self._pulled()), default=0.0)

    def snap(self):
        """Strings that are pulled apart. They are gone afterwards."""
        over = [x for x, pull in self._pulled() if pull > x[1].strong]
        self.strings = [x for x in self.strings if x not in over]
        return over

    def jaws(self):
        """Dura on the footplate where the jaws close: mm in every slice under them.

        Also what is pressed into its upper half. The wall there is squeezed, not gone.
        """
        row, tip, top = self.at
        a = self.wall[self.slices_of(row)][..., :2]
        b = np.roll(a, -1, axis=1)
        right, half = tip - self.punch.rim_mm, top - self.punch.plate_mm / 2
        left = right - self.punch.bite_mm
        start, end = part(a, b, (0, left, 1), (0, right, -1), (1, half, 1))
        return (np.maximum(end - start, 0) * np.linalg.norm(b - a, axis=-1)).sum(1)

    def close(self):
        """The jaws close and take the ligament with them. Returns the cut bands."""
        row, tip, _ = self.at
        before = self.hooked()
        i = self.slices_of(row)
        self.cut[i] = np.maximum(self.cut[i], tip - self.punch.rim_mm)
        left = self.hooked()
        return [x for x in before if x not in left]
