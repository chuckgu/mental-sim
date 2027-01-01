"""One anatomy of the face, fitted to any person.

Every structure is laid down once on the mean face, as places on its skin and depths
there. Another person has the same places with another shape and another skull. So what
lies under a place can be asked of everybody in the same way.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import Delaunay

from . import anatomy
from .shapes import SHUT, Shapes
from .skull import Skull
from .surface import Surface

MODES = {"skin": 0, "smas": 1, "bone": 2}
FAR = 34.0  # mm, nothing hard is looked for deeper than this


@dataclass
class Structure:
    """A muscle, gland, vessel or nerve of one side: its points as places and depths."""

    name: str
    side: int  # 1 left, -1 right, 0 both
    group: str
    face: np.ndarray  # triangle of the skin over each point
    share: np.ndarray  # of its corners
    depth: np.ndarray  # shares of the three ways to give a depth, and the three values
    faces: np.ndarray | None  # triangles of a body; None for a line
    grain: np.ndarray | None = None  # across the fibres
    radius: np.ndarray | None = None  # of a line, mm
    fill: dict | None = None  # of a body that fills the space over the bone


def within(x, y, line):
    """Points inside a closed line in the plane."""
    inside = np.zeros(len(x), bool)
    for (a, b), (c, d) in zip(line, np.roll(line, -1, 0)):
        if b != d:
            inside ^= ((b > y) != (d > y)) & (x < (c - a) * (y - b) / (d - b) + a)
    return inside


def curve(p, n, closed=False):
    """A smooth line through `p`: `n` points, evenly apart in the first three axes."""
    p = np.asarray(p, float)
    if closed:
        q, pieces = np.concatenate([p[-1:], p, p[:2]]), len(p)
    else:
        q, pieces = (
            np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]),
            len(p) - 1,
        )
    u = np.linspace(0, pieces, 40 * pieces + 1)
    i = np.minimum(u.astype(int), pieces - 1)
    t = (u - i)[:, None]
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    x = 2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
    x = 0.5 * (x + (3 * b - a - 3 * c + d) * t**3)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1))]
    at = np.linspace(0, s[-1], n + 1)[:-1] if closed else np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, x[:, j]) for j in range(x.shape[1])], 1)


def spread(values, n):
    """Values given evenly along something, read at `n` places."""
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(values)), values)


def depths(given):
    """Shares of the three ways and the values, for a list of ("skin", mm) and so on."""
    out = np.zeros((len(given), 6))
    for row, (way, mm) in zip(out, given):
        row[MODES[way]], row[3 + MODES[way]] = 1, mm
    return out


def thicker(depth, half):
    """The upper and the lower side of a sheet whose middle has the given depth."""
    up, low = depth.copy(), depth.copy()
    for way, sign in ((0, 1), (1, 1), (2, -1)):  # mm above the bone count upwards
        up[:, 3 + way] -= sign * half * depth[:, way]
        low[:, 3 + way] += sign * half * depth[:, way]
    return np.r_[up, low]


def sheet(n, m, closed=False):
    """Triangles of a body from two grids of `n` by `m` points, one over the other."""
    top = np.arange(n * m).reshape(n, m)
    low = top + n * m
    if closed:
        top, low = (np.concatenate([g, g[:1]]) for g in (top, low))
    quads = [
        np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
        for g in (top, low[:, ::-1])
    ]
    rims = [(top[:, 0], low[:, 0]), (low[:, -1], top[:, -1])]
    if not closed:
        rims += [(low[0], top[0]), (top[-1], low[-1])]
    quads += [np.stack([a[:-1], b[:-1], b[1:], a[1:]], 1) for a, b in rims]
    q = np.concatenate(quads)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


class Atlas:
    """The mean face with everything laid down on it."""

    def __init__(self):
        self.shapes, self.skull = Shapes(), Skull()
        self.faces = self.shapes.faces
        self.v, self.eyes = self.shapes.face()
        n = len(self.v)
        self.top = self.v[:, 2].max()
        self.skin = Surface(self.v, self.faces)
        f = self.faces
        i, j = f[:, [0, 1, 2, 1, 2, 0]].ravel(), f[:, [1, 2, 0, 0, 1, 2]].ravel()
        near = sp.coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
        near.data[:] = 1
        count = np.maximum(np.asarray(near.sum(1)).ravel(), 1)
        self.flat = (sp.eye(n) - sp.diags(1 / count) @ near).tocsr()
        self.stiff = (self.flat.T @ self.flat).tocsr()
        self.down = self.inwards(self.v)
        self.skin_mm = self.field(anatomy.SKIN_MM)
        self.epidermis_um = self.field(anatomy.EPIDERMIS_UM)
        self.smas_mm = self.field(anatomy.SMAS_MM)
        front, x, z = self.v[:, 1] < -100, self.v[:, 0], self.v[:, 2] - self.top
        lid = np.array(anatomy.LID_RING, float)
        self.lid = front & (within(x, z, lid) | within(-x, z, lid))
        self.near_face = (z > -226) & (self.v[:, 1] < -42)
        self.structures = []
        for side in (1, -1):
            for name, given in anatomy.BANDS.items():
                self._band(name, side, **given)
            for name, given in anatomy.RINGS.items():
                given = dict(given)
                if not given.pop("single", False):
                    self._ring(name, side, **given)
                elif side > 0:
                    self._ring(name, 0, **given)
            for name, given in anatomy.REGIONS.items():
                self._region(name, side, **given)
            for group, lines in (
                ("artery", anatomy.ARTERIES),
                ("vein", anatomy.VEINS),
                ("nerve", anatomy.NERVES),
                ("gland", anatomy.DUCTS),
            ):
                for name, given in lines.items():
                    self._line(name, side, group, **given)

    def smooth(self, x, steps, by=0.5):
        for _ in range(steps):
            x = x - by * (self.flat @ x)
        return x

    def inwards(self, v):
        """The way in at every vertex: the inner normal, smoothed until no two cross."""
        a, b, c = v[self.faces].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        out = np.zeros_like(v)
        for k in range(3):
            np.add.at(out, self.faces[:, k], n)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        out *= -np.sign(((v - v.mean(0)) * out).sum())
        out = self.smooth(out, 60)
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def spot(self, side, a, z, hand=1):
        """A place of the mean face: the point, its triangle and its corners' shares."""
        z = self.top + z
        if side == "f":
            start, way = [hand * a, -400, z], [0, 1, 0]
        else:
            start, way = [hand * 400, a, z], [-hand, 0, 0]
        t, h = self.skin.ray([start], way)
        if h[0] < 0:
            raise ValueError(f"No skin at {side} {a} {z - self.top:.1f}")
        p = np.array([start], float) + t[0] * np.array(way, float)
        return p[0], h[0], self.skin.weights(p, h)[0]

    def spots(self, path, hand):
        return np.array([self.spot(*p[:3], hand=hand or 1)[0] for p in path])

    def field(self, given):
        """The smoothest values over the skin that pass near those given at places."""
        i, x = [], []
        for (side, a, z), value, _ in given:
            for hand in (1,) if side == "f" and a == 0 else (1, -1):
                p = self.spot(side, a, z, hand)[0]
                i.append(np.linalg.norm(self.v - p, axis=1).argmin())
                x.append(value)
        n = len(self.v)
        known = sp.coo_matrix((np.ones(len(i)), (i, i)), (n, n)).tocsr()
        b = np.zeros(n)
        np.add.at(b, i, x)
        m = 40 * self.stiff + 0.02 * self.flat + known + 1e-9 * sp.eye(n)
        return sla.spsolve(m.tocsc(), b)

    def _keep(self, name, side, group, p, depth, faces, **more):
        q, h = self.skin.near(p)
        w = self.skin.weights(q, h)
        self.structures.append(Structure(name, side, group, h, w, depth, faces, **more))

    def _band(self, name, side, path, width, thick, n=36, m=9):
        controls = [p[3] for p in path]
        k = len(path)
        more = np.c_[depths(controls), spread(width, k), spread(thick, k)]
        line = curve(np.c_[self.spots(path, side), more], n)
        c, h = self.skin.near(line[:, :3])
        along = np.gradient(c, axis=0)
        down = (self.down[self.faces[h]] * self.skin.weights(c, h)[..., None]).sum(1)
        across = np.cross(along, down)
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        u, end = np.linspace(-1, 1, m), np.linspace(0, 1, n)
        end = np.minimum(end, 1 - end)
        wide = line[:, 9] * np.clip(0.5 + 6 * end, 0, 1) ** 0.7
        p = c[:, None] + (wide[:, None] * u)[..., None] * across[:, None]
        p = self.skin.near(p.reshape(-1, 3))[0]
        half = line[:, 10, None] / 2 * np.sqrt(1 - 0.92 * u**2)
        half = (half * np.sqrt(np.clip(8 * end, 0.25, 1))[:, None]).ravel()
        depth = thicker(np.repeat(line[:, 3:9], m, 0), half)
        grain = np.tile((u + 1) / 2, 2 * n)
        self._keep(name, side, "muscle", np.r_[p, p], depth, sheet(n, m), grain=grain)

    def _ring(self, name, side, inner, outer, depth, thick, n=72, m=8):
        a, b = (curve(self.spots(x, side), n, True) for x in (inner, outer))
        u = np.linspace(0, 1, m)
        p = a[:, None] * (1 - u[:, None]) + b[:, None] * u[:, None]
        p = self.skin.near(p.reshape(-1, 3))[0]
        d = depths(depth)
        d = d[:1] * (1 - u[:, None]) + d[1:] * u[:, None]
        half = spread(thick, m) / 2 * np.sqrt(np.clip(5 * np.minimum(u, 1 - u), 0.3, 1))
        d = thicker(np.tile(d, (n, 1)), np.tile(half, n))
        grain = np.tile(u, 2 * n)
        self._keep(name, side, "muscle", np.r_[p, p], d, sheet(n, m, True), grain=grain)

    def _region(
        self, name, side, line, top, thick, edge, to, on_bone=False, group="muscle"
    ):
        step = 2.2  # mm between the points
        ring = curve(np.c_[np.array(line, float), np.zeros(len(line))], 120, True)[
            :, :2
        ]
        low, high = ring.min(0), ring.max(0)
        grid = np.meshgrid(*(np.arange(a, b, step) for a, b in zip(low, high)))
        grid = np.stack(grid, -1).reshape(-1, 2)
        away = np.linalg.norm(grid[:, None] - ring, axis=2).min(1)
        inner = within(*grid.T, ring) & (away > 0.6 * step)
        flat = np.r_[ring, grid[inner]]
        share = np.r_[np.zeros(len(ring)), np.clip(away[inner] / edge, 0, 1) ** 0.55]
        tri = Delaunay(flat).simplices
        tri = tri[within(*flat[tri].mean(1).T, ring)]
        p = np.array([self.spot("s", a, z, side)[0] for a, z in flat])
        x = ((flat[:, 0] - low[0]) / (high[0] - low[0]))[:, None]
        d = depths(top)
        d = d[:1] * (1 - x) + d[1:] * x
        n, k = len(flat), np.arange(len(ring))
        nxt = np.roll(k, -1)
        rim = np.r_[np.c_[k, nxt, nxt + n], np.c_[k, nxt + n, k + n]]
        grain = None
        if to is not None:  # the fibres run to one point
            off = flat - to
            reach = np.median(np.linalg.norm(off, axis=1)) / 30
            grain = np.tile(np.arctan2(off[:, 1], off[:, 0]) * reach, 2)
        fill = dict(
            thick=thick,
            share=np.tile(share, 2),
            low=np.repeat([False, True], n),
            on_bone=on_bone,
        )
        faces = np.r_[tri, tri[:, ::-1] + n, rim]
        self._keep(
            name, side, group, np.r_[p, p], np.r_[d, d], faces, grain=grain, fill=fill
        )

    def _line(self, name, side, group, path, radius):
        p = self.spots(path, side)
        more = np.c_[depths([x[3] for x in path]), spread(radius, len(path))]
        long = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        line = curve(np.c_[p, more], max(6, int(long / 2.5)))
        self._keep(
            name, side, group, line[:, :3], line[:, 3:9], None, radius=line[:, 9]
        )


class Person:
    """A face: skin, skull and the depth of every layer under each of its vertices."""

    def __init__(self, atlas, **shape):
        self.atlas = atlas
        shape.setdefault("more", SHUT)
        self.v, self.eyes = atlas.shapes.face(**shape)
        self.faces = atlas.faces
        self.top = self.v[:, 2].max()
        self.skin = Surface(self.v, self.faces)
        self.down = atlas.inwards(self.v)
        self.parts = atlas.skull.under(self.skin, self.down, self._spot, self.eyes)
        names = list(self.parts)
        v, f, k = atlas.skull.joined(names, self.parts)
        self.hard = Surface(v, f)
        self.what = np.array([atlas.skull.kind(n) for n in names])[k]
        self.skin_mm, self.epidermis_um = atlas.skin_mm, atlas.epidermis_um
        self.hard_mm = self._floor()
        least = self.skin_mm + 0.05
        most = np.maximum(self.hard_mm - 0.6, least + 0.01)
        self.smas_mm = np.clip(atlas.smas_mm, least, most)

    def _spot(self, side, a, z, hand=1):
        _, h, w = self.atlas.spot(side, a, z, hand)
        return w @ self.v[self.faces[h]]

    def _floor(self):
        """Depth of the first hard part. Openings of the skull are bridged over."""
        t, h = self.hard.ray(self.v - 20 * self.down, self.down, FAR + 20)
        mm, near = t - 20, self.atlas.near_face
        eye = (h >= 0) & (self.what[np.maximum(h, 0)] == "eye")
        known = (h >= 0) & ~eye & (mm > 1) & (mm < FAR - 1) & ~self.atlas.lid
        known |= ~near
        mm = np.where(near, mm, 9.0)
        i, j = np.flatnonzero(known), np.flatnonzero(~known)
        rows = self.atlas.stiff[j]
        mm[j] = sla.spsolve(rows[:, j].tocsc(), -(rows[:, i] @ mm[i]))
        mm = np.where(self.atlas.lid, 3.6, mm)
        return self.atlas.smooth(np.clip(mm, self.skin_mm + 0.9, FAR), 12)

    def layer(self, mm):
        """The surface `mm` under the skin."""
        return self.v + self.down * np.asarray(mm)[:, None]

    def points(self, s):
        """Where the points of a structure lie in this person, and how deep."""
        f = self.faces[s.face]

        def mix(a):
            w = s.share[..., None] if a.ndim > 1 else s.share
            return (a[f] * w).sum(1)

        p, d = mix(self.v), mix(self.down)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        smas, bone, skin = mix(self.smas_mm), mix(self.hard_mm), mix(self.skin_mm)
        t, h = self.hard.ray(p - 5 * d, d, 45)
        true = np.where((h >= 0) & (t > 6), t - 5, 99.0)  # the bone, not smoothed
        way, mm = s.depth[:, :3], s.depth[:, 3:]
        z = mm[:, 0] + way[:, 1] * smas + mm[:, 1] + way[:, 2] * bone - mm[:, 2]
        if s.fill:
            if s.fill["on_bone"]:
                close = np.abs(true - bone) < 6
                bone = np.where(close, np.minimum(true, bone + 2), bone)
            room = np.maximum(np.minimum(z + s.fill["thick"], bone - 0.3) - z, 0.15)
            thick = room * s.fill["share"]
            if s.fill["on_bone"]:
                z = np.where(
                    s.fill["low"], bone - 0.1, bone - 0.1 - np.maximum(thick, 0.9)
                )
            else:
                z = z + 0.45 * room + np.where(s.fill["low"], 0.55, -0.45) * thick
        bone = np.minimum(bone, true)
        half = 0.0 if s.radius is None else s.radius
        z = np.clip(z, np.minimum(skin + half, bone - 0.4), bone - 0.3)
        at = p + d * z[:, None]
        for _ in range(3):  # in a crease the skin beside is nearer than that above
            way = at - self.skin.near(at)[0]
            far = np.linalg.norm(way, axis=1)
            way = np.where(far[:, None] > 0.05, way / np.maximum(far, 1e-9)[:, None], d)
            short = np.minimum(0.6 * skin, 0.9 * z) + half - far
            at = at + way * np.maximum(short, 0)[:, None]
        return at, z
