"""A Kerrison punch under the ligamentum flavum, beside the dural sac, in cross-section.

The punch works from the open side towards the other one. Its footplate slides
under the ligament. Whatever lies on the footplate when the jaws close is cut: the
ligament, and the dura if it got there. The closing is not worked out here, only
the state before it. The midline band is a chain that the punch can push against
but not break. Units: N, mm, MPa, per millimetre along the spine.
"""

from dataclasses import dataclass
import math

import numpy as np

from .sac import BALANCE, CONTACT, SINK, Sac

HARD = 10 * CONTACT  # of everything here. A wedged fold pushes with over 1 N.
BAND_MM = 0.1  # half the thickness of the band
WIDE_MM = 30.0  # further than anything here
MOVE_MM = 0.1  # of the punch at a time, much less than the footplate is thick
GIVE = 6  # steps in which the sac gives way to each of these


@dataclass(frozen=True)
class Punch:
    """Seen from the side, with the shaft standing on the back of the footplate."""

    plate_mm: float = 2.0  # thickness of the footplate
    bite_mm: float = 3.0  # what one closing takes
    rim_mm: float = 0.5  # of the footplate, in front of the cut
    shaft_mm: float = 3.0
    edge_mm: float = 0.4  # radius of the edges
    wide_mm: float = 3.0  # along the spine

    def boxes(self, tip, top):
        """Footplate and shaft, for a tip here and an upper face at this height."""
        back = tip - self.rim_mm - self.bite_mm
        low = top - self.plate_mm
        yield (back - self.shaft_mm, low), (tip, top), self.edge_mm
        yield (back - self.shaft_mm, low), (back, top + WIDE_MM), self.edge_mm


def outside(points, low, high, edge):
    """Distance to a box with round edges, its direction and its curvature."""
    low, high = np.array(low), np.array(high)
    q = points - (low + high) / 2
    a = np.abs(q) - ((high - low) / 2 - edge)
    sign = np.where(q < 0, -1.0, 1.0)
    out = np.maximum(a, 0)
    r = np.hypot(*out.T)
    u = np.zeros_like(q)
    k = r > 0
    u[k] = (sign * out)[k] / r[k, None]
    k = np.flatnonzero(~k)
    axis = a[k].argmax(axis=1)
    u[k, axis] = sign[k, axis]
    d = r + np.minimum(a.max(axis=1), 0) - edge
    bend = np.where((a > 0).all(axis=1), 1 / np.maximum(r, 1e-9), 0.0)
    return d, u, bend


class Site(Sac):
    """The sac under a ligament that is gone on the left, as far as `edge_mm`."""

    def __init__(self, section, seed=0, *, edge_mm=-6.0, thick_mm=4.4, punch=Punch()):
        super().__init__(section, seed)
        s = section
        self.edge_mm, self.thick, self.punch = edge_mm, thick_mm, punch
        self.lid = False  # the ligament is a box now
        self.firm, self.flat = HARD, BALANCE  # per mm, or it drifts without end
        self.at = None  # tip of the footplate and height of its upper face
        self.band = np.zeros((0, 2), int)
        self.top = np.array([0.0, s.roof])
        if s.slack_mm is not None:
            long = s.gap_mm + s.slack_mm
            m = max(3, math.ceil(long / 0.3))
            t = np.arange(1, m)[:, None] / m
            chain = self.top + t * (self.wall[0] - self.top)
            chain[:, 0] += 0.05 * np.sin(np.pi * t[:, 0])
            self.x = np.concatenate([self.x, chain.ravel()])
            k = np.concatenate([[-1], self.last + np.arange(m - 1), [0]])
            self.band, self.link = np.c_[k[:-1], k[1:]], long / m
        for name in ("held", "hook", "length", "share"):  # the chain replaces them
            setattr(self, name, getattr(self, name)[:0])
        self.stiff = CONTACT * max(len(self.band), 1)

    def free(self):
        self.x, self.band = self.x[: 2 * self.last], self.band[:0]
        return self

    @property
    def tissue(self):
        """The ligament that is left."""
        roof = self.section.roof
        return (self.edge_mm, roof), (WIDE_MM, roof + self.thick), 0.3

    @property
    def tool(self):
        return [] if self.at is None else list(self.punch.boxes(*self.at))

    def _solid(self, points):
        """What the ligament and the punch stop, and how thick it is."""
        n = self.n
        k = np.r_[np.arange(n), np.arange(self.last, len(points))]
        r = np.full(len(k), BAND_MM)
        r[:n] = self.section.wall_mm / 2
        return k, r

    def _links(self, points):
        a = points[self.band[:, 0]]
        a[self.band[:, 0] < 0] = self.top
        q = points[self.band[:, 1]] - a
        r = np.maximum(np.hypot(*q.T), 1e-9)
        return q / r[:, None], r, np.maximum(r - self.link, 0)

    def _work(self, points, g):
        e = 0.0
        k, near = self._solid(points)
        for box in (self.tissue, *self.tool):
            d, u, _ = outside(points[k], *box)
            into = np.minimum(d - near, 0)
            e += 0.5 * HARD * (into @ into)
            g[k] += HARD * into[:, None] * u
        if len(self.band):
            e += SINK / 10 * points[self.last :, 1].sum()
            g[self.last :, 1] += SINK / 10
            u, _, over = self._links(points)
            e += 0.5 * self.stiff * (over @ over)
            f = self.stiff * over[:, None] * u
            np.add.at(g, self.band[:, 1], f)
            up = self.band[:, 0] >= 0
            np.add.at(g, self.band[up, 0], -f[up])
        return e

    def _stiffen(self, points, add, between):
        eye = np.eye(2)
        k, near = self._solid(points)
        for box in (self.tissue, *self.tool):
            d, u, bend = outside(points[k], *box)
            hit = d < near
            into, u = (d - near)[hit], u[hit]
            uu = u[:, :, None] * u[:, None, :]
            block = uu + (into * bend[hit])[:, None, None] * (eye - uu)
            add(k[hit], k[hit], HARD * block)
        if len(self.band):
            u, r, over = self._links(points)
            uu = u[:, :, None] * u[:, None, :]
            block = (over > 0)[:, None, None] * uu
            block += (over / r)[:, None, None] * (eye - uu)
            up = self.band[:, 0] >= 0
            between(self.band[up, 0], self.band[up, 1], self.stiff * block[up])
            add(self.band[~up, 1], self.band[~up, 1], self.stiff * block[~up])

    def _pull(self, x):
        if not len(self.band):
            return 0.0
        return float(self.stiff * self._links(x.reshape(-1, 2))[2][0])

    @property
    def push(self):
        """What the sac and the band do to the punch: force across and up, N."""
        points = self.x.reshape(-1, 2)
        k, near = self._solid(points)
        total = np.zeros(2)
        for box in self.tool:
            d, u, _ = outside(points[k], *box)
            total += HARD * (np.minimum(d - near, 0)[:, None] * u).sum(axis=0)
        return total * self.punch.wide_mm

    def move(self, tip, top):
        """Bring the punch here in a straight line. The sac gives way slowly."""
        end = np.array([tip, top], float)
        start = end if self.at is None else np.array(self.at)
        count = max(1, math.ceil(np.abs(end - start).max() / MOVE_MM))
        for k in range(1, count + 1):
            self.at = tuple(start + (end - start) * k / count)
            left = iter(range(GIVE - 1, -1, -1))
            self.settle(self.head_cm, enough=lambda _: next(left) == 0)
        return self

    def reach(self, below_mm=0.0):
        """Slide the footplate under the ligament, this far below it, for a bite."""
        p, top = self.punch, self.section.roof - below_mm
        self.at = self.edge_mm - 0.3, self.section.roof + self.thick
        self.move(self.edge_mm - 0.3, top)
        self.move(self.edge_mm + p.bite_mm + p.rim_mm, top)
        return self.settle(self.head_cm)

    def _between(self, points, radius=0.0):
        """Points on the footplate, where the jaws would close."""
        p, (tip, top) = self.punch, self.at
        x, right = points[:, 0], tip - p.rim_mm
        return (x > right - p.bite_mm) & (x < right) & (points[:, 1] > top - radius)

    @property
    def bitten(self):
        """Nodes of the wall that the jaws would close on."""
        return np.flatnonzero(self._between(self.wall))

    @property
    def jaws(self):
        """What they would close on: mm of dura, roots, and links of the band."""
        band = self.x[2 * self.last :].reshape(-1, 2)
        return dict(
            dura_mm=float(len(self.bitten) * self.rest),
            roots=int(self._between(self.cores, self.section.root_mm / 4).sum()),
            band=int(self._between(band).sum()),
        )
