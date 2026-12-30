"""Explicit surfaces and spring connectivity for a procedural test insert."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates

from ..navigation.fixtures import bone
from ..atlas.scans import ZERO
from . import CASES


@lru_cache(maxsize=12)
def fixture(code):
    if code not in CASES:
        raise ValueError("CT")
    return fit_bone(bone(code))


def fit_bone(b):
    # Locate the lowest segmented occupancy beneath a fixed artificial opening.
    x, y, z = np.mgrid[-3:4:0.75, -4:4:0.75, -6:0:0.75]
    points = np.array([x.ravel(), y.ravel(), z.ravel()])
    options = []
    for a in np.arange(-5.0, 0.01, 0.5):
        pos = np.array([a, -8.0, b.bottom])
        labels = map_coordinates(b.labels, (pos + ZERO)[:, None] + points, order=0)
        options.append((np.mean(labels > 0) + 0.007 * (a + 5) ** 2, a))
    center = np.array([min(options)[1], -8.0, b.bottom])
    # Proxy parameter from shape of the local CT, not a measured tissue property.
    thickness = b.meta["sampled_thickness_mm"]
    return center, float(thickness)


class Patch:
    def __init__(self, code, offset=0.0, scale=1.0, nonlinear=True, *, source=None):
        self.center, thick = fixture(code) if source is None else fit_bone(source)
        self.code = code
        self.shift = (thick - 12) * 0.055 + offset
        self._build(scale, nonlinear)

    @classmethod
    def under_window(cls):
        """CT-free insert beneath a prepared window. The block takes the flanks."""
        p = cls.__new__(cls)
        p.center = np.zeros(3)
        p.code = "insert"
        p.shift = 0.0
        p._build(1.0, True, flanks=False)
        return p

    def _build(self, scale, nonlinear, *, flanks=True):
        self.points = []
        self.ids = []
        self.faces = [[] for _ in range(4)]
        self.fixed = []
        self.connections = set()
        self.tube(0, 22, 24, lambda y: (1.52 + 0.09 * np.sin(y / 2), -3.53), 2.14, 2.18)
        self.tube(
            1,
            25,
            10,
            lambda y: (
                -2.13 + 0.073 * y + 0.10 * np.sin(y),
                -1.72 + 0.08 * np.sin(0.7 * y) + self.shift,
            ),
            0.61,
            0.61,
            True,
        )
        for sign in (-1, 1) if flanks else ():
            self.tube(
                3,
                20,
                14,
                lambda y: (
                    sign * (4.32 + 0.12 * np.cos(y / 2)),
                    2.85 + 0.12 * np.sin(y * 0.6),
                ),
                1.24,
                1.55,
                True,
            )
        self.sheet()
        self.rest = np.ascontiguousarray(self.points, dtype=float)
        self.tags = np.array(self.ids, dtype=np.int32)
        self.faces = [np.array(f, np.int32) for f in self.faces]
        self.fixed = np.asarray(self.fixed, bool)
        self.edges = np.array(sorted(self.connections), dtype=np.int32)
        a, b = self.edges.T
        diff = self.rest[b] - self.rest[a]
        length = np.linalg.norm(diff, axis=1)
        tag = self.tags[a]
        direction = (diff[:, 1] / length) ** 2
        # Tension preload closes the seam until a local bridge is severed.
        L = length * (1 - 0.05 * direction * (tag == 2))
        strength = np.array([0.082, 0.095, 0.083, 0.063])[tag] * scale
        fib = np.array([1.4, 0.85, 1.9, 1.65])[tag] * direction
        self.spring = np.ascontiguousarray(
            np.c_[L, strength * (1 + fib), (1.8 + 0.8 * fib) * nonlinear]
        )
        self.seams = np.flatnonzero(
            (tag == 2) & (self.rest[a, 1] * self.rest[b, 1] < 0)
        )
        self.seam_pairs = self.edges[self.seams]
        self.network()
        self.props = np.ascontiguousarray(
            np.c_[
                np.array([0.014, 0.016, 0.009, 0.013])[self.tags] * scale,
                np.array([0.26, 0.22, 0.24, 0.32])[self.tags],
                np.array([0.19, 0.23, 0.24, 0.15])[self.tags] * scale,
                (~self.fixed).astype(float),
                self.tags.astype(float),
            ]
        )
        self.maps = [self.tags == i for i in range(4)]

    def node(self, tag, point, fix):
        i = len(self.points)
        self.points.append(point)
        self.ids.append(tag)
        self.fixed.append(fix)
        return i

    def edge(self, a, b):
        if a != b:
            self.connections.add((min(a, b), max(a, b)))

    def quad(self, tag, a, b, c, d):
        self.faces[tag].extend([(a, b, c), (a, c, d)])
        for i, j in ((a, b), (b, c), (c, d), (d, a), (a, c), (b, d)):
            self.edge(i, j)

    def tube(self, tag, n, m, path, rx, rz, core=False):
        prev = older = last_axis = None
        for j, y in enumerate(np.linspace(-5.6, 5.6, n)):
            x, z = path(y)
            fix = j in (0, n - 1)
            # Continuous cross sections. The two volumetric structures also
            # have radial spokes and closed sections at the fixture ends.
            width = {
                0: 1 + 0.025 * np.cos(y),
                1: 1 + 0.09 * np.sin(0.8 * y),
                3: 0.72 + 0.3 * np.cos(y * 0.255),
            }[tag]
            ring = [
                self.node(
                    tag,
                    (x + rx * width * np.cos(t), y, z + rz * width * np.sin(t)),
                    fix,
                )
                for t in np.arange(m) * (2 * np.pi / m)
            ]
            if core:
                axis = self.node(tag, (x, y, z), fix)
                for a in ring:
                    self.edge(a, axis)
                if fix:
                    for i in range(m):
                        self.faces[tag].append(
                            (axis, ring[i - 1], ring[i])
                            if not j
                            else (axis, ring[i], ring[i - 1])
                        )
                if j:
                    self.edge(axis, last_axis)
                last_axis = axis
            for i in range(m):
                if not core:
                    # Circumferential bending chords maintain a hollow shell.
                    self.edge(ring[i], ring[i - 2])
                if j:
                    self.quad(tag, prev[i - 1], ring[i - 1], ring[i], prev[i])
                    if j > 1:
                        self.edge(older[i], ring[i])
            older, prev = prev, ring

    def sheet(self):
        ys = np.r_[np.linspace(-5, -0.21, 11), np.linspace(0.21, 5, 11)]
        grid = np.empty((2, 21, len(ys)), dtype=np.int32)
        for k, i, j in np.ndindex(grid.shape):
            x = (i - 10) * 0.46
            y = ys[j]
            z = 0.06 + 0.13 * np.cos(x * 0.51) + 0.04 * np.sin(y) + 0.43 * k
            grid[k, i, j] = self.node(
                2, (x, y, z), i in (0, 20) or j in (0, len(ys) - 1)
            )
        # Each half has its own triangles down the incision wall. The bridging
        # quads are removable and never leave a triangle spanning a cut.
        self.bridges = []
        for k in range(2):
            for i, j in product(range(20), range(21)):
                a, b, c, d = (
                    grid[k, i, j],
                    grid[k, i + 1, j],
                    grid[k, i + 1, j + 1],
                    grid[k, i, j + 1],
                )
                if j == 10:
                    self.bridges.extend([i, i])
                else:
                    self.bridges.extend([-1, -1])
                self.quad(2, a, b, c, d)
        for i, j in product(range(21), range(22)):
            self.edge(*grid[:, i, j])
            if i:
                self.edge(grid[0, i - 1, j], grid[1, i, j])
            if j and j != 11:
                self.edge(grid[1, i, j - 1], grid[0, i, j])
        for i in range(20):
            for j in (0, 10, 11, 21):
                self.quad(
                    2,
                    grid[0, i, j],
                    grid[1, i, j],
                    grid[1, i + 1, j],
                    grid[0, i + 1, j],
                )
                self.bridges.extend([-1, -1])
        for i in (0, 20):
            for j in range(21):
                self.quad(
                    2,
                    grid[0, i, j],
                    grid[1, i, j],
                    grid[1, i, j + 1],
                    grid[0, i, j + 1],
                )
                self.bridges.extend([-1, -1])
        self.grid = grid

    def network(self):
        # A Y-shaped perfused surrogate attached to material points. Each
        # severed branch loses its conductance and gains two outlet ports.
        paths = [[(10, j) for j in range(21, 14, -1)]]
        for s in (-1, 1):
            paths.append(
                [(10, 15)] + [(10 + s * min(3, 15 - j), j) for j in range(14, -1, -1)]
            )
        nodes = []
        pipes = []
        terminals = []
        for arm in paths:
            q = None
            for j, (x, y) in enumerate(arm):
                node = self.grid[1, x, y]
                if node not in nodes:
                    nodes.append(node)
                p = nodes.index(node)
                if j:
                    pipes.append([q, p])
                q = p
            terminals.append(p)
        self.ports = np.array(nodes)
        self.pipes = np.array(pipes, dtype=int)
        self.outlets = terminals[1:]
        self.pipe_ids = []
        for i, j in self.pipes:
            pair = tuple(sorted([self.ports[i], self.ports[j]]))
            self.pipe_ids.append(pair)
        edge_lookup = {tuple(edge): i for i, edge in enumerate(self.edges)}
        self.pipe_index = np.array([edge_lookup[p] for p in self.pipe_ids])
