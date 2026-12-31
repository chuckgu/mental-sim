"""The dural sac in cross-section while water presses on it from outside.

A closed elastic wall. Its ventral side is bound to the ligament behind the
vertebral bodies, nerve roots lie inside as free round strands, and a band may
hold the dorsal midline up to the ligamentum flavum. Everything is per millimetre
along the spine and slow: a state is a minimum of the energy that the sac reaches
by creeping down from the state before it. Units: N, mm, MPa.
"""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigh

from .dura_fibers import G0

CM = 9.80665e-5  # MPa under 1 cm of water
CONTACT = 0.05  # N/mm2 for each node, numerical: 15 cm of water sink in 0.005 mm
STRIDE = 0.05  # mm, less than half a wall, so that nothing passes through it
BALANCE = 1.0e-7  # N/mm left over at a node; the water puts about 1e-4 on it
FLOAT = 1.0e-9  # N/mm2, holds the roots that nothing touches
SINK = 1.0e-5  # N/mm, weight of a root in the liquid. About twenty times the real
# one, which is still nothing beside the water, so that they come to rest sooner.
REACH = 4.0  # mm, from the side of the sac to where a tie is anchored
FOLD_MM = 3.0  # a crest this far above its sides is called a fold
BITE_MM = 2.0  # below the crest, what the jaws of a punch would hold


@dataclass(frozen=True)
class Section:
    """A sac that is round when no water presses, and what surrounds it."""

    area_mm2: float = 100.0
    wall_mm: float = 0.171
    modulus_mpa: float = 3 * float(G0[1])  # around the sac, at small strain
    roots: int = 20
    root_mm: float = 1.3
    gap_mm: float = 1.0  # from the round sac to the ligament above it
    slack_mm: float | None = 0.0  # of the midline band; None without a band
    band_mm: float = 1.0
    sleeve_mm: float | None = None  # slack of a tie on each side, at mid height
    bed_mm: float = 4.0  # width bound to the vertebral bodies
    uneven_mm: float = 0.1  # how far the start departs from the round sac
    fine: float = 1.0  # more nodes than the default by this factor

    @cached_property
    def radius(self):
        return math.sqrt(self.area_mm2 / math.pi)

    @cached_property
    def nodes(self):
        """Closer than the wall is thick, or two walls could sink into each other."""
        round_mm = 2 * math.pi * self.radius
        return 4 * math.ceil(self.fine * round_mm / (0.8 * self.wall_mm) / 4)

    @cached_property
    def bending(self):
        return self.modulus_mpa * self.wall_mm**3 / 12  # N mm

    @cached_property
    def roof(self):
        """Height of the underside of the ligament over the ventral floor."""
        return 2 * self.radius + self.wall_mm + self.gap_mm


def strands(s, random):
    """A loose heap of roots on the floor of the sac, different for every seed.

    They may overlap a little here. The first creep of the sac parts them.
    """
    inside = s.radius - (s.wall_mm + s.root_mm) / 2
    centre = s.radius + s.wall_mm / 2
    share = s.roots * (s.root_mm / (2 * inside + s.root_mm)) ** 2
    if inside <= 0 or share > 0.6:
        raise ValueError("The roots do not fit into the sac")
    points, tries = np.zeros((0, 2)), 0
    while len(points) < s.roots:
        top = min(tries / 2000 - 1, 1.0)
        q = inside * random.uniform((-1, -1), (1, top))
        if np.hypot(*q) < inside:
            if len(points) == 0 or np.hypot(*(points - q).T).min() > 0.8 * s.root_mm:
                points = np.vstack([points, q])
        tries += 1
    return points + np.array([0.0, centre])


class Sac:
    def __init__(self, section=Section(), seed=0):
        """The seed bends the round sac a little and places the roots."""
        s = self.section = section
        n = self.n = s.nodes
        a = np.pi / 2 + 2 * np.pi * np.arange(n) / n  # the first is the midline
        ring = s.radius * np.c_[np.cos(a), np.sin(a)]
        ring[:, 1] += s.radius + s.wall_mm / 2
        self.random = random = np.random.default_rng(seed)
        self.x = np.concatenate([ring, strands(s, random)]).ravel()
        self.last = n + s.roots  # of the wall and the roots; tools may add points
        self.lid = True  # the ligament covers everything
        self.firm = CONTACT  # of the wall and the roots against each other
        self.flat = FLOAT  # so little curvature does not make a ridge
        self.rest = 2 * s.radius * math.sin(math.pi / n)
        self.bend = 2 * math.pi / n / self.rest  # of the relaxed wall
        self.head_cm, self.most_pull = None, 0.0
        for k in range(2, 6):
            u, v = s.uneven_mm / (k - 1) * random.normal(size=2)
            bump = u * np.cos(k * a) + v * np.sin(k * a)
            self.x[: 2 * n] += (bump[:, None] * np.c_[np.cos(a), np.sin(a)]).ravel()

        def around(centre, width):
            k = int(round(width / 2 / self.rest))
            return (centre + np.arange(-k, k + 1)) % n

        self.bed = around(n // 2, s.bed_mm)
        self.bed_x = ring[self.bed, 0]
        # Ties: wall nodes, the points they hang from and their slack length.
        ties = []
        if s.slack_mm is not None:
            top = np.array([0.0, s.roof - s.wall_mm / 2])
            ties.append((around(0, s.band_mm), top, s.gap_mm + s.slack_mm))
        if s.sleeve_mm is not None:
            for k, side in ((n // 4, -1), (3 * n // 4, 1)):
                far = ring[k] + np.array([side * REACH, 0.0])
                ties.append((around(k, s.band_mm), far, REACH + s.sleeve_mm))
        self.held = np.concatenate([t[0] for t in ties] or [np.zeros(0, int)])
        self.hook = np.concatenate(
            [np.tile(t[1], (len(t[0]), 1)) for t in ties] or [np.zeros((0, 2))]
        )
        self.length = np.concatenate([np.full(len(t[0]), t[2]) for t in ties] or [[]])
        self.share = np.concatenate(
            [np.full(len(t[0]), CONTACT / len(t[0])) for t in ties] or [[]]
        )
        i, j = np.triu_indices(n, 1)
        arc = np.minimum(j - i, n - (j - i)) * self.rest
        far = arc > 3 * s.wall_mm + 0.3  # nearer ones are held apart by bending
        a, b = np.triu_indices(s.roots, 1)
        r, w = np.divmod(np.arange(s.roots * n), n)
        self.pairs = np.concatenate([i[far], a + n, r + n]), np.concatenate(
            [j[far], b + n, w]
        )
        self.near = np.concatenate(
            [
                np.full(far.sum(), s.wall_mm),
                np.full(len(a), s.root_mm),
                np.full(len(r), (s.root_mm + s.wall_mm) / 2),
            ]
        )

    @property
    def wall(self):
        return self.x[: 2 * self.n].reshape(-1, 2)

    @property
    def cores(self):
        return self.x[2 * self.n : 2 * self.last].reshape(-1, 2)

    def _edges(self, x):
        w = x[: 2 * self.n].reshape(-1, 2)
        d = np.roll(w, -1, axis=0) - w
        length = np.hypot(*d.T)
        angle = np.arctan2(d[:, 1], d[:, 0])
        turn = np.remainder(angle - np.roll(angle, 1) + np.pi, 2 * np.pi) - np.pi
        s = self.section
        tension = s.modulus_mpa * s.wall_mm * (length / self.rest - 1)
        moment = s.bending * (turn / self.rest - self.bend)
        return w, d, length, tension, moment

    def _touching(self, points):
        q = points[self.pairs[0]] - points[self.pairs[1]]
        k = np.flatnonzero((q * q).sum(axis=1) < self.near**2)
        q = q[k]
        r = np.hypot(*q.T)
        return self.pairs[0][k], self.pairs[1][k], q / r[:, None], r, self.near[k]

    def _ties(self, w):
        q = w[self.held] - self.hook
        r = np.maximum(np.hypot(*q.T), 1e-9)
        return q / r[:, None], r, np.maximum(r - self.length, 0)

    def _plates(self):
        s = self.section
        yield 1, s.wall_mm / 2
        if self.lid:
            yield -1, s.roof - s.wall_mm / 2

    def energy(self, x, head_cm):
        """Energy and its gradient, in N mm and N, per mm along the spine."""
        s, n, p = self.section, self.n, head_cm * CM
        w, d, length, tension, moment = self._edges(x)
        points = x.reshape(-1, 2)
        g = np.zeros_like(points)
        e = 0.5 * self.rest / (s.modulus_mpa * s.wall_mm) * (tension @ tension)
        e += 0.5 * self.rest / s.bending * (moment @ moment)
        # Along each edge, and across it from the change of the moment.
        across = np.c_[-d[:, 1], d[:, 0]] / (length**2)[:, None]
        f = (tension / length)[:, None] * d
        f += (moment - np.roll(moment, -1))[:, None] * across
        g[:n] += np.roll(f, 1, axis=0) - f
        after, before = np.roll(w, -1, axis=0), np.roll(w, 1, axis=0)
        e += 0.5 * p * (w[:, 0] * after[:, 1] - after[:, 0] * w[:, 1]).sum()
        g[:n, 0] += 0.5 * p * (after[:, 1] - before[:, 1])
        g[:n, 1] += 0.5 * p * (before[:, 0] - after[:, 0])
        for sign, edge in self._plates():
            into = np.minimum(sign * (w[:, 1] - edge), 0)
            e += 0.5 * CONTACT * (into @ into)
            g[:n, 1] += sign * CONTACT * into
        e += SINK * points[n:, 1].sum() + self._work(points, g)
        g[n:, 1] += SINK
        i, j, u, r, near = self._touching(points)
        e += 0.5 * self.firm * ((r - near) @ (r - near))
        f = self.firm * (r - near)[:, None] * u
        np.add.at(g, i, f)
        np.add.at(g, j, -f)
        u, r, over = self._ties(w)
        e += 0.5 * (self.share * over) @ over
        g[self.held] += (self.share * over)[:, None] * u
        q = w[self.bed] - np.c_[self.bed_x, np.full(len(self.bed), s.wall_mm / 2)]
        e += 0.5 * CONTACT * (q * q).sum()
        g[self.bed] += CONTACT * q
        return e, g.ravel()

    def _work(self, points, g):
        """Energy of whatever a tool adds. Adds to the gradient."""
        return 0.0

    def _stiffen(self, points, add, between):
        """Second derivative of what `_work` returns."""

    def tangent(self, x, head_cm):
        """Second derivative of the energy."""
        s, n, p = self.section, self.n, head_cm * CM
        w, d, length, tension, moment = self._edges(x)
        size, eye = len(x), np.eye(2)
        rows, columns, values = [], [], []

        def add(i, j, block):
            """Blocks of 2 x 2 between the points i and j."""
            i, j = np.broadcast_arrays(np.asarray(i), np.asarray(j))
            r = 2 * i[:, None, None] + np.array([[0, 0], [1, 1]])
            c = 2 * j[:, None, None] + np.array([[0, 1], [0, 1]])
            rows.append(r.ravel())
            columns.append(c.ravel())
            values.append(np.broadcast_to(block, r.shape).ravel())

        def between(i, j, block):
            add(i, i, block)
            add(j, j, block)
            add(i, j, -block)
            add(j, i, -block)

        here = np.arange(n)
        after, before = (here + 1) % n, (here - 1) % n
        t = d / length[:, None]
        tt = t[:, :, None] * t[:, None, :]
        across = np.c_[-d[:, 1], d[:, 0]] / (length**2)[:, None]
        dx, dy = d.T
        twist = np.stack([2 * dx * dy, dy**2 - dx**2, dy**2 - dx**2, -2 * dx * dy], -1)
        twist = twist.reshape(-1, 2, 2) / (length**4)[:, None, None]
        stiff, bend = s.modulus_mpa * s.wall_mm / self.rest, s.bending / self.rest
        block = stiff * tt + (tension / length)[:, None, None] * (eye - tt)
        block += (moment - moment[after])[:, None, None] * twist
        block += 2 * bend * across[:, :, None] * across[:, None, :]
        between(here, after, block)
        block = -bend * across[:, :, None] * across[before][:, None, :]
        for a, one in ((after, 1), (here, -1)):
            for b, other in ((here, 1), (before, -1)):
                add(a, b, one * other * block)
                add(b, a, one * other * block.transpose(0, 2, 1))
        turn = 0.5 * p * np.array([[0.0, 1.0], [-1.0, 0.0]])
        add(here, after, turn)
        add(here, before, -turn)
        for sign, edge in self._plates():
            k = np.flatnonzero(sign * (w[:, 1] - edge) < 0)
            add(k, k, CONTACT * np.diag([0.0, 1.0]))
        i, j, u, r, near = self._touching(x.reshape(-1, 2))
        uu = u[:, :, None] * u[:, None, :]
        between(i, j, self.firm * (uu + (1 - near / r)[:, None, None] * (eye - uu)))
        u, r, over = self._ties(w)
        uu = u[:, :, None] * u[:, None, :]
        block = (over > 0)[:, None, None] * uu
        block += (over / r)[:, None, None] * (eye - uu)
        add(self.held, self.held, self.share[:, None, None] * block)
        add(self.bed, self.bed, CONTACT * eye)
        self._stiffen(x.reshape(-1, 2), add, between)
        where = np.concatenate(rows) * size + np.concatenate(columns)
        flat = np.bincount(where, np.concatenate(values), minlength=size * size)
        return flat.reshape(size, size)

    def settle(self, head_cm, enough=None, most=6000):
        """Creep to rest with this much water outside, less the pressure inside.

        Stop on the way once `enough` says so.
        """
        x = self.x + 1e-4 * self.random.normal(size=self.x.size)
        e, g = self.energy(x, head_cm)
        drag, diagonal = 1e-4, np.arange(len(x))
        for steps in range(most):
            h = self.tangent(x, head_cm)
            rest = np.abs(g).max() < BALANCE
            if rest:
                h[diagonal, diagonal] += self.flat
                try:
                    cho_factor(h)
                    break
                except LinAlgError:  # balanced on a ridge: fall to one side
                    x = x + 0.02 * eigh(h, subset_by_index=[0, 0])[1][:, 0]
                    e, g = self.energy(x, head_cm)
                    h = self.tangent(x, head_cm)
            while True:
                m = h.copy()
                m[diagonal, diagonal] += drag
                try:
                    step = -cho_solve(cho_factor(m), g)
                except LinAlgError:
                    drag *= 4
                    continue
                if np.abs(step).max() > STRIDE:
                    drag *= 2
                    continue
                e1, g1 = self.energy(x + step, head_cm)
                if e1 <= e + 1e-4 * (g @ step) or np.abs(step).max() < 1e-7:
                    break
                drag *= 4
            x, e, g = x + step, e1, g1
            self.x = x
            self.most_pull = max(self.most_pull, self._pull(x))
            if enough is not None and enough(self):
                break
            drag = max(drag / 3, FLOAT)
        else:
            raise RuntimeError(f"The sac does not settle at {head_cm:g} cm")
        self.x, self.head_cm, self.steps = x, head_cm, steps
        return self

    @property
    def area(self):
        w = self.wall
        after = np.roll(w, -1, axis=0)
        return float(0.5 * (w[:, 0] * after[:, 1] - after[:, 0] * w[:, 1]).sum())

    def height(self, at):
        """Of the dorsal surface over the ventral floor, at a distance sideways.

        Zero where the sac does not reach.
        """
        a = self.wall
        b = np.roll(a, -1, axis=0)
        k = (a[:, 0] - at) * (b[:, 0] - at) <= 0
        if not k.any():
            return 0.0
        a, b = a[k], b[k]
        run = np.where(b[:, 0] == a[:, 0], 1.0, b[:, 0] - a[:, 0])
        z = a[:, 1] + (at - a[:, 0]) / run * (b[:, 1] - a[:, 1])
        return float(z.max() + self.section.wall_mm / 2)

    @property
    def _midline(self):
        return self.hook[:, 1] > self.section.roof - self.section.wall_mm

    def free(self):
        """Cut the midline band."""
        k = ~self._midline
        self.held, self.hook = self.held[k], self.hook[k]
        self.length, self.share = self.length[k], self.share[k]
        return self

    def _pull(self, x):
        u, _, over = self._ties(x[: 2 * self.n].reshape(-1, 2))
        return float(-(self.share * over * u[:, 1])[self._midline].sum())

    @property
    def pull(self):
        """Upward force of the midline band, N for each mm along the spine."""
        return self._pull(self.x)

    @property
    def crest(self):
        """The highest point of the dorsal surface: where, and how high."""
        w = self.wall
        k = int(w[:, 1].argmax())
        return float(w[k, 0]), float(w[k, 1] + self.section.wall_mm / 2)

    @property
    def rise(self):
        """How far the crest stands above the sac 3 mm to its sides."""
        x, top = self.crest
        return top - max(self.height(x - 3), self.height(x + 3))

    @property
    def crossed(self):
        """Whether the wall cuts through itself. It never should."""
        a = self.wall
        b = np.roll(a, -1, axis=0)

        def side(p, q, r):
            u, v = q - p, r - p
            return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

        i, j = np.triu_indices(self.n, 2)
        apart = (i > 0) | (j < self.n - 1)
        i, j = i[apart], j[apart]
        one = side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) < 0
        other = side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) < 0
        return bool((one & other).any())

    @property
    def caught(self):
        """Roots right under the crest."""
        return int((self.cores[:, 1] > self.crest[1] - BITE_MM).sum())
