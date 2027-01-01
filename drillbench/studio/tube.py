"""The dural sac in three dimensions while water presses on a part of it.

`sac.py` solves one cross-section, as if the water pressed everywhere along the spine
and the dura had no length. Here sections stand one behind the other and the wall
between them resists: it is far tougher along the spine than around it. Each section
touches itself, its roots and whatever surrounds it in its own plane, as in `sac.py`.
A state is a minimum of the energy that the sac reaches by creeping down from the state
before it. Units: N, mm, MPa. x goes sideways, y to the back and z along the spine.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import cached_property, lru_cache
import math

import numpy as np
from scipy.linalg.blas import dsbmv
from scipy.linalg.lapack import dpbtrf, spbtrf, spbtrs

from .dura_fibers import G0
from .native import library
from .sac import CM, Section, strands

FIRM = 0.36  # N/mm3, pressure for each mm that two surfaces sink into each other
BALANCE = 1.0e-6  # N left over at a node. The water puts about 5e-4 on it.
SINK = 1.0e-5  # N/mm, weight of a root in the liquid, see `sac.py`
FLOAT = 1.0e-8  # N/mm, holds the roots that nothing touches
STRIDE = 0.08  # mm at a time, less than half a wall: two never pass each other
ROUGH = 3.0e-3  # of what is left of a step when it is taken


@dataclass(frozen=True)
class Tube:
    """A sac that is round when no water presses, and the canal around it."""

    area_mm2: float = 100.0
    wall_mm: float = 0.171
    around_mpa: float = 3 * float(G0[1])  # at small strain, as `along_mpa`
    along_mpa: float = 3 * float(G0[0])
    shear_mpa: float = float(G0[1])  # not measured
    sheet: float = 1.0  # bending along the spine, as a share of a solid wall
    roots: int = 20
    root_mm: float = 1.3
    root_bend: float = 0.05  # N mm2
    gap_mm: float = 1.0  # from the round sac to the ligament above it
    bed_mm: float = 4.0  # width bound to the vertebral bodies
    uneven_mm: float = 0.1  # how far the start departs from the round sac
    long_mm: float = 40.0
    beyond_mm: float = 60.0  # of sac behind each end, which gives way along the spine
    liquor_cm: float = 15.0  # of water, pressure inside
    wet_mm: float = 20.0  # length that the irrigation presses on
    fade_mm: float = 5.0  # over which its pressure fades on each side
    around_mm: float = 0.5  # between the nodes
    along_mm: float = 1.0  # between the slices

    @cached_property
    def radius(self):
        return math.sqrt(self.area_mm2 / math.pi)

    @cached_property
    def nodes(self):
        return 4 * math.ceil(2 * math.pi * self.radius / self.around_mm / 4)

    @cached_property
    def slices(self):
        """Odd, so that one of them is in the middle."""
        return 2 * round(self.long_mm / self.along_mm / 2) + 1

    @cached_property
    def roof(self):
        """Height of the underside of the ligament over the ventral floor."""
        return 2 * self.radius + self.wall_mm + self.gap_mm


class _Shape(ct.Structure):
    _fields_ = [
        *((k, ct.c_int) for k in ("n", "m", "roots", "size", "band", "far")),
        *((k, ct.c_double) for k in ("rest", "along", "bend", "ring", "line", "shear")),
        *((k, ct.c_double) for k in ("fold", "firm", "soft", "wall", "root", "sink")),
    ]


@lru_cache(maxsize=1)
def _kernel():
    kernel = library("tube").tube
    kernel.argtypes = [ct.POINTER(_Shape)] + [ct.c_void_p] * 6
    kernel.restype = ct.c_double
    return kernel


class Sac3:
    """A sac under a ligament that covers all of it, with nothing between the two."""

    def __init__(self, shape=Tube(), seed=0):
        s = self.shape = shape
        n, m = self.n, self.m = s.nodes, s.slices
        self.random = random = np.random.default_rng(seed)
        self.z = s.along_mm * (np.arange(m) - m // 2)
        self.weight = np.full(m, s.along_mm)
        self.weight[[0, -1]] /= 2
        a = np.pi / 2 + 2 * np.pi * np.arange(n) / n  # the first is the midline
        round_ = np.c_[np.cos(a), np.sin(a)]
        ring = s.radius * round_ + [0.0, s.radius + s.wall_mm / 2]
        self.rest = 2 * s.radius * math.sin(math.pi / n)
        wall = np.zeros((m, n, 3))
        wall[..., :2] = ring
        wall[..., 2] = self.z[:, None]
        for k in range(2, 6):
            for way in (np.cos(k * a), np.sin(k * a)):
                wave = sum(
                    random.normal()
                    * np.cos(q * np.pi * self.z / s.long_mm + random.uniform(0, 6.3))
                    for q in range(3)
                )
                bump = s.uneven_mm / (k - 1) / 1.5 * wave[:, None] * way
                wall[..., :2] += bump[..., None] * round_
        heap = np.zeros((0, 2))
        if s.roots:
            same = dict(area_mm2=s.area_mm2, wall_mm=s.wall_mm)
            heap = strands(Section(**same, roots=s.roots, root_mm=s.root_mm), random)
        # Every slice holds its wall, three numbers a node, and then its roots, two.
        # The wall is folded flat, so that neighbours never stand far from each other.
        i = np.arange(n)
        place = 3 * np.where(i <= n // 2, np.maximum(2 * i - 1, 0), 2 * (n - i))
        self.size = 3 * n + 2 * s.roots
        self.node = self.size * np.arange(m)[:, None] + place
        self.core = self.size * np.arange(m)[:, None] + 3 * n + 2 * np.arange(s.roots)
        self.x = np.zeros(m * self.size)
        self.x[self.node[..., None] + np.arange(3)] = wall
        self.x[self.core[..., None] + np.arange(2)] = heap
        self.band = self.size + 8  # of the matrix, without what `_step` adds to it
        k = int(round(s.bed_mm / 2 / self.rest))
        bed = (n // 2 + np.arange(-k, k + 1)) % n if s.bed_mm else np.zeros(0, int)
        self.home = np.zeros_like(self.x)
        self.home[self.node + 2] = self.z[:, None]
        for c in range(2):
            self.home[self.node[:, bed] + c] = ring[bed, c]
        self.firm = FIRM  # of everything but the bed and the roots
        self.head_cm, self.drag, self.steps = None, 1e-4, 0
        self.enough = np.full_like(self.x, BALANCE)
        for c in range(2):  # the heap of roots rolls on for long and changes little
            self.enough[self.core + c] = 10 * BALANCE
        self._steady(bed)

    def _steady(self, bed):
        """Second derivatives that do not depend on the state.

        A bend along the spine ties three slices. The tie between the outer two would
        double the band of the matrix. It is left out of it, as much is put on its
        diagonal, and `_step` makes up for both.
        """
        s, n, m = self.shape, self.n, self.m
        rows, columns, values = [], [], []
        self.far = np.zeros(self.size)

        def chain(at, width, stiff):
            """Resistance of three in a row along the spine to a bend."""
            at = (at[..., None] + np.arange(width)).reshape(m, -1)
            k = stiff / s.along_mm**3
            self.far[at[0]] = k
            for p, a in enumerate((1.0, -2.0, 1.0)):
                for q, b in enumerate((1.0, -2.0, 1.0)):
                    rows.append(at[p : m - 2 + p].ravel())
                    columns.append(at[q : m - 2 + q].ravel())
                    values.append(np.full(rows[-1].size, a * b * k))

        def hold(at, stiff):
            rows.append(at.ravel())
            columns.append(at.ravel())
            values.append(np.broadcast_to(stiff, at.shape).ravel())

        solid = s.along_mpa * s.wall_mm**3 / 12
        chain(self.node, 3, s.sheet * solid * self.rest)
        if s.roots:
            chain(self.core, 2, s.root_bend)
        hold(self.node[[0, -1]] + 2, s.along_mpa * s.wall_mm * self.rest / s.beyond_mm)
        for c in range(2):
            hold(self.node[:, bed] + c, FIRM * self.rest * self.weight[:, None])
        r, c, v = self.linear = tuple(map(np.concatenate, (rows, columns, values)))
        own = np.zeros((m, self.size))
        own[:-2] += self.far
        own[2:] += self.far
        self.own = own.ravel()
        low = (r >= c) & (r - c <= self.band)
        at = c[low] * (self.band + 1) + r[low] - c[low]
        at, back = np.unique(at, return_inverse=True)
        self.steady = at, np.bincount(back, v[low])

    # -- pieces --------------------------------------------------------------------
    def _wall(self, x):
        return x[self.node[..., None] + np.arange(3)]

    @property
    def wall(self):
        return self._wall(self.x)

    @property
    def cores(self):
        return self.x[self.core[..., None] + np.arange(2)]

    def pressure(self, head_cm):
        """Outside less inside at every slice, MPa. Only inside where no water comes."""
        s = self.shape
        t = np.clip((s.wet_mm / 2 + s.fade_mm - np.abs(self.z)) / s.fade_mm, 0, 1)
        share = t * t * (3 - 2 * t)
        return CM * (share * head_cm - (1 - share) * s.liquor_cm)

    def _plane(self, into, out, push, block):
        """Nodes against a level plane. `into` is negative where one sinks in."""
        i, j = np.nonzero(into < 0)
        k, deep = self.firm * self.rest * self.weight[i], into[i, j]
        at = self.node[i, j] + 1
        push(at, (out * k * deep)[:, None])
        block(at, k[:, None, None])
        return 0.5 * (k * deep**2).sum()

    def _around(self, wall, push, block, tie):
        """What surrounds the sac: here the floor and the ligament."""
        s, y = self.shape, wall[..., 1]
        e = self._plane(y - s.wall_mm / 2, 1.0, push, block)
        return e + self._plane(s.roof - s.wall_mm / 2 - y, -1.0, push, block)

    def _constants(self):
        s = self.shape
        return _Shape(
            *(self.n, self.m, s.roots, self.size, self.band),
            int((3 * s.wall_mm + 0.3) / self.rest) + 1,
            *(self.rest, s.along_mm, 2 * math.pi / self.n / self.rest),
            *(k * s.wall_mm for k in (s.around_mpa, s.along_mpa, s.shear_mpa)),
            s.around_mpa * s.wall_mm**3 / 12,
            *(self.firm, FIRM, s.wall_mm, s.root_mm, SINK),
        )

    def energy(self, x, head_cm, stiffness=False):
        """Energy, its gradient and, on request, the lower band of its derivative."""
        g, k = np.zeros_like(x), None
        if stiffness:
            k = np.zeros((self.band + 1) * x.size)
        water = self.pressure(head_cm)
        data = self.node, self.weight, water, x, g
        e = _kernel()(
            self._constants(),
            *(a.ctypes.data for a in data),
            k.ctypes.data if stiffness else None,
        )
        r, c, v = self.linear
        f = np.bincount(r, v * (x - self.home)[c], minlength=x.size)
        e += 0.5 * f @ (x - self.home)
        g += f

        def push(at, f):
            """Forces on the numbers that start at `at`."""
            np.add.at(g, at[:, None] + np.arange(f.shape[1]), f)

        def block(at, v):
            """And their own derivative."""
            if stiffness:
                for a in range(v.shape[1]):
                    for b in range(a + 1):
                        np.add.at(k, (at + b) * (self.band + 1) + a - b, v[:, a, b])

        def tie(at, h, s):
            """`s` times the square of this row, on numbers of one slice."""
            if stiffness:
                r, c = np.repeat(at, len(at)), np.tile(at, len(at))
                low = r >= c
                v = s * np.outer(h, h).ravel()[low]
                np.add.at(k, c[low] * (self.band + 1) + r[low] - c[low], v)

        if stiffness:
            at, v = self.steady
            k[at] += v
        return e + self._around(self._wall(x), push, block, tie), g, k

    # -- rest ----------------------------------------------------------------------
    def creep(self, head_cm, most, rough=1.0):
        """At most this many steps downhill. True once everything is in balance.

        `rough` is how many times as much as at rest may be left over.
        """
        x, drag = self.x, self.drag
        e, g, k = self.energy(x, head_cm, True)
        for _ in range(most):
            if (np.abs(g) < rough * self.enough).all():
                break
            while True:
                step = self._step(k, g, drag)
                if step is None:
                    drag *= 4
                    continue
                far = np.abs(step).max() / STRIDE
                if far > 1:
                    drag *= 1.5 * far if far < 8 else 12
                    continue
                new = self.energy(x + step, head_cm, True)
                if new[0] <= e + 1e-4 * (g @ step) or far < 1e-6:
                    break
                drag *= 4
            x, (e, g, k) = x + step, new
            self.steps += 1
            # The more drag the shorter the step: aim at two thirds of the longest.
            drag = max(drag * min(max(1.5 * far, 0.2), 1.5), FLOAT)
        self.x, self.drag, self.head_cm, self.tangent = x, drag, head_cm, k
        self.left = float(np.abs(g / self.enough).max())  # one at balance
        return self.left < rough

    def settle(self, head_cm, most=3000):
        """Creep to rest with this much water outside, less the pressure inside."""
        self.drag, self.steps, shaken = 1e-4, 0, 0
        self.x = self.x + 1e-4 * self.random.normal(size=self.x.size)
        while self.creep(head_cm, most - self.steps):
            if shaken > 3 or self._valley():
                return self
            shaken += 1  # balanced on a ridge: fall to one side
            self.x = self.x + 0.02 * self.random.normal(size=self.x.size)
        raise RuntimeError(f"The sac does not settle at {head_cm:g} cm")

    def _step(self, k, g, drag):
        """The step to the bottom of the energy as it bends here, with this much drag.

        None if it has no bottom. The factor has single precision, which takes half the
        time, and lacks the ties between slices two apart. Conjugate gradients with the
        whole matrix make up for both in a few rounds.
        """
        a = k.reshape(self.band + 1, -1, order="F").copy(order="F")
        a[0] += drag + self.own
        c, bad = spbtrf(np.asarray(a, np.float32), lower=1, overwrite_ab=1)
        if bad:
            return None

        def solve(r):
            return spbtrs(c, r.astype(np.float32), lower=1)[0].ravel().astype(float)

        x, r = np.zeros_like(g), -g
        z = solve(r)
        p, size = z, r @ z
        enough = ROUGH**2 * size
        while size > enough:
            kp = dsbmv(self.band, 1.0, a, p, lower=1) + self._tie(p)
            curve = p @ kp
            if curve <= 0:
                return None
            x = x + size / curve * p
            r = r - size / curve * kp
            z = solve(r)
            old, size = size, r @ z
            p = z + size / old * p
        return x

    def _tie(self, p):
        """What the matrix lacks, times `p`."""
        p = p.reshape(self.m, -1)
        pull = self.far * (p[2:] - p[:-2])
        out = np.zeros_like(p)
        out[:-2] += pull
        out[2:] -= pull
        return out.ravel()

    def _valley(self):
        """Whether the energy rises from here in every direction."""
        wide, n = 2 * self.size, self.x.size
        a = np.zeros((wide + 1, n), order="F")
        a[: self.band + 1] = self.tangent.reshape(self.band + 1, n, order="F")
        a[0] += FLOAT
        a[wide, : n - wide] += np.tile(self.far, self.m - 2)
        return not dpbtrf(a, lower=1, overwrite_ab=1)[1]

    # -- what it looks like ----------------------------------------------------------
    @property
    def areas(self):
        a = self.wall[..., :2]
        b = np.roll(a, -1, axis=1)
        return 0.5 * (a[..., 0] * b[..., 1] - b[..., 0] * a[..., 1]).sum(1)

    def free(self, at):
        """Height of the free space under the ligament, `at` mm beside the midline."""
        a = self.wall[..., :2]
        b = np.roll(a, -1, axis=1)
        meets = (a[..., 0] - at) * (b[..., 0] - at) <= 0
        run = np.where(b[..., 0] == a[..., 0], 1.0, b[..., 0] - a[..., 0])
        y = a[..., 1] + (at - a[..., 0]) / run * (b[..., 1] - a[..., 1])
        top = np.where(meets, y, -1.0).max(1) + self.shape.wall_mm / 2
        return self.shape.roof - np.maximum(top, 0.0)

    @property
    def crest(self):
        """Distance from the ligament to the highest point of every slice."""
        return self.shape.roof - self.wall[..., 1].max(1) - self.shape.wall_mm / 2
