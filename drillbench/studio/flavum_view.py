"""What the endoscope sees of the sac, the ligament, the band and the punch.

The camera stands beside the shaft and looks down at 60 degrees over the horizon, as
in the laminotomy task. What the ligament covers stays covered. Colours are chosen,
not measured. Units: mm in the frame of `tube.py`.
"""

import ctypes as ct
from functools import lru_cache
import math

import numpy as np

from .native import library

SIZE = 360
AWAY_MM, SEES_MM = 20.0, 17.0  # from the lens to the midline, and how much fits there
UP_DEG, ROUND_DEG = 60.0, 35.0  # over the horizon, and out of the plane of the punch
DURA, LIGAMENT, BAND, STEEL, BONE, FLESH = range(6)
COLOURS = np.array(
    [
        (0.84, 0.81, 0.83),
        (0.94, 0.82, 0.60),
        (0.93, 0.90, 0.84),
        (0.52, 0.55, 0.59),
        (0.88, 0.80, 0.66),
        (0.55, 0.24, 0.20),
    ]
)
BUMPY = np.array([0.10, 0.22, 0.10, 0.02, 0.10, 0.10])
DEEP = np.array([0.12, 0.38, 0.12, 0.12, 0.12, 0.12])  # light from within
PALE, RED = np.array([0.92, 0.84, 0.72]) ** 2.2, np.array([0.80, 0.50, 0.38]) ** 2.2
SHINE = np.array([0.35, 0.50, 0.2, 0.5, 0.15, 0.25])
GLOSS = np.array([60.0, 45.0, 25.0, 40.0, 20.0, 30.0])
AIM_MM = np.array([-1.0, 0.0, 0.0])  # across, up, along by the robot's zero
TILT_DEG = 35.0  # of the shaft away from the camera, once it is above the ligament
FAR_MM = 12.0  # the ligament is not drawn further out than this
GAP_MM = 0.03  # between steel and a ligament that it touches, or both would flicker
ROUND_MM = 0.5  # of its cut edge that catches the light as if it were round
STEP_MM = 0.05  # a smaller step between two slices of it is not drawn
ENDS = 5.0  # as much shorter are its fibres where one looks onto their ends
RELIEF_MM = 0.016  # that they stand out


@lru_cache(maxsize=1)
def _raster():
    f = library("raster").raster
    f.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 2 + [ct.c_int, ct.c_void_p, ct.c_int]
    f.argtypes += [ct.c_void_p] * 3
    f.restype = None
    return f


class Mesh:
    """Vertices with normals and a place in their own texture, faces and materials."""

    def __init__(self):
        self.at, self.normal, self.skin, self.face, self.kind = [], [], [], [], []
        self.count = 0

    def sheet(self, points, skin, kind, closed=False):
        """A grid of points, smooth across its faces. `closed` joins the last column."""
        m, n = points.shape[:2]
        pad = (
            np.concatenate([points[:, -1:], points, points[:, :1]], 1) if closed else 0
        )
        along = np.gradient(points, axis=0) if m > 1 else np.zeros_like(points)
        across = (pad[:, 2:] - pad[:, :-2]) if closed else np.gradient(points, axis=1)
        normal = np.cross(across, along)
        i, j = np.mgrid[: m - 1, : n if closed else n - 1]
        a, b = i * n + j, i * n + (j + 1) % n
        faces = np.stack([a, b, a + n, b, b + n, a + n], -1).reshape(-1, 3)
        self._add(points, normal, skin, faces, kind)

    def plates(self, corners, skin, kind, normal=None):
        """Four-sided pieces. They look flat unless every corner has its own normal."""
        corners = np.asarray(corners, float)
        if normal is None:
            a, b = corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0]
            normal = np.repeat(np.cross(a, b)[:, None], 4, 1)
        first = 4 * np.arange(len(corners))[:, None]
        faces = (first + [0, 1, 2, 0, 2, 3]).reshape(-1, 3)
        self._add(corners, np.asarray(normal, float), skin, faces, kind)

    def _add(self, points, normal, skin, faces, kind):
        normal = normal.reshape(-1, 3)
        size = np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        self.at.append(points.reshape(-1, 3))
        self.normal.append(normal / size)
        self.skin.append(np.asarray(skin, float).reshape(-1, 2))
        self.face.append(faces + self.count)
        self.kind.append(np.full(len(faces), kind))
        self.count += len(self.at[-1])


def finer(a, times, axis, closed=False):
    """Catmull-Rom between the given points along an axis."""
    a = np.moveaxis(a, axis, 0)
    n = len(a)
    if closed:
        q = np.arange(n * times) / times
        k = np.floor(q).astype(int)
        p = [a[(k + d) % n] for d in (-1, 0, 1, 2)]
    else:
        q = np.arange((n - 1) * times + 1) / times
        k = np.minimum(np.floor(q).astype(int), n - 2)
        p = [a[np.clip(k + d, 0, n - 1)] for d in (-1, 0, 1, 2)]
    t = (q - k).reshape(-1, *[1] * (a.ndim - 1))
    b = (
        p[1]
        + t * (p[2] - p[0]) / 2
        + t**2 * (p[0] - 2.5 * p[1] + 2 * p[2] - p[3] / 2)
        + t**3 * (1.5 * (p[1] - p[2]) + (p[3] - p[0]) / 2)
    )
    return np.moveaxis(b, 0, axis)


def _rounded(low, high, radius, steps=4):
    """Outline of a rectangle with round corners, counter-clockwise."""
    low, high = np.array(low, float), np.array(high, float)
    turn = np.linspace(0, math.pi / 2, steps + 1)
    out = []
    for k, corner in enumerate(((1, 1), (0, 1), (0, 0), (1, 0))):
        c = np.where(corner, high - radius, low + radius)
        a = turn + k * math.pi / 2
        out.append(c + radius * np.c_[np.cos(a), np.sin(a)])
    return np.concatenate(out)


def _bar(mesh, rings, kind):
    """A solid through outlines of the same number of corners, one behind the other."""
    rings = np.asarray(rings, float)
    mesh.sheet(
        rings[:, [*range(rings.shape[1]), 0]],
        np.zeros((len(rings), rings.shape[1] + 1, 2)),
        kind,
    )
    for a in rings[[0, -1]]:
        b = np.roll(a, -1, axis=0)
        c = np.broadcast_to(a.mean(0), a.shape)
        mesh.plates(np.stack([a, b, c, c], 1), np.zeros((len(a), 4, 2)), kind)


def _shaft(mesh, low, high, bottom, bend):
    """A column over a rectangle across and along, upright at first and then tilted."""
    ring = _rounded(low, high, 0.4)
    tilt = math.tan(math.radians(TILT_DEG))
    rings = [
        np.c_[ring[:, 0], np.full(len(ring), y), ring[:, 1] + tilt * max(y - bend, 0)]
        for y in (bottom, bend, bend + 14.0)
    ]
    _bar(mesh, rings, STEEL)


def build(sac, punch_at=None, jaws="open"):
    """Everything there is to see, as one mesh."""
    mesh = Mesh()
    s, wall, z = sac.shape, sac.wall, sac.z
    # The sac, with the length round it and along it as the place in its texture.
    fine = finer(finer(wall, 2, 1, closed=True), 2, 0)
    m, n = fine.shape[:2]
    step = np.linalg.norm(np.diff(fine, axis=1, append=fine[:, :1]), axis=2)
    skin = np.stack([np.cumsum(step, 1), np.broadcast_to(fine[..., 2], (m, n))], -1)
    mesh.sheet(fine, skin, DURA, closed=True)
    _ligament(mesh, sac)
    _hang(mesh, sac)
    if punch_at is not None:
        row, tip, height = punch_at
        p = sac.punch
        near, far = row - p.wide_mm / 2 + GAP_MM, row + p.wide_mm / 2 - GAP_MM
        back = tip - p.rim_mm - p.bite_mm - GAP_MM
        height = height - GAP_MM
        low = height - p.plate_mm
        ring = _rounded((back - p.shaft_mm, low), (tip, height), p.edge_mm)
        _bar(mesh, [np.c_[ring, np.full(len(ring), v)] for v in (near, far)], STEEL)
        bend = height + sac.thick + 1.5
        _shaft(mesh, (back - p.shaft_mm, near), (back, far), height - 0.5, bend)
        blade = height + 0.1 if jaws == "closing" else bend
        _shaft(mesh, (back, near), (tip - p.rim_mm, far), blade, bend)
    _around(mesh, s.roof, s.roof + sac.thick)
    return mesh


def _ligament(mesh, sac):
    """One block for every slice. Towards the cut its edges look round."""
    half, end, r = sac.shape.along_mm / 2, FAR_MM, ROUND_MM
    left, up, down = (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
    high, low = (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0)
    roof, top = sac.shape.roof, sac.shape.roof + sac.thick
    plates, skins, normals = [], [], []
    # Neighbours that are lifted almost alike meet half-way. A small step between them
    # would look like a crack.
    step = np.diff(sac.rise)
    meet = np.where(np.abs(step) < STEP_MM, step / 2, 0.0)
    near, far = sac.rise - np.r_[0.0, meet], sac.rise + np.r_[meet, 0.0]
    for z, cut, p, q in zip(sac.z, sac.cut, near, far):
        if cut >= end - r:
            continue
        a, b = z - half, z + half
        # Around the section: where a strip starts and ends, and which way it looks.
        way = [(end, top, up), (cut + r, top, up), (cut, top, high)]
        way += [(cut, top - r, left), (cut, roof + r, left), (cut, roof, low)]
        way += [(cut + r, roof, down), (end, roof, down)]
        for (x, y, n), (u, v, m) in zip(way, way[1:]):
            one, two = [(x, y + p, a), (u, v + p, a)], [(u, v + q, b), (x, y + q, b)]
            plates.append(one + two)
            normals.append([n, m, m, n])
            k = 1 if x == u else 0
            skins.append([(c[k], c[2]) for c in plates[-1]])
        for at, h, side in ((a, p, -1.0), (b, q, 1.0)):  # across the fibres
            one = [(cut, roof + h, at), (end, roof + h, at)]
            plates.append(one + [(end, top + h, at), (cut, top + h, at)])
            normals.append([(0.0, 0.0, side)] * 4)
            skins.append([(c[0], ENDS * c[1]) for c in plates[-1]])
    mesh.plates(plates, skins, LIGAMENT, normals)


def _around(mesh, roof, top):
    """The bed of the sac and the rim of the bone that was opened."""
    floor = [(-20, -0.5, -20), (20, -0.5, -20), (20, -0.5, 20), (-20, -0.5, 20)]
    rim = [
        [
            (-10, roof - 2, -20),
            (-10, top + 1, -20),
            (-10, top + 1, 20),
            (-10, roof - 2, 20),
        ],
        [
            (-10, top + 1, -20),
            (-20, top + 2, -20),
            (-20, top + 2, 20),
            (-10, top + 1, 20),
        ],
    ]
    mesh.plates([floor], np.array([[p[::2] for p in floor]]), FLESH)
    mesh.plates(
        rim, np.array([[p[1:] for p in rim[0]], [p[::2] for p in rim[1]]]), BONE
    )


def _round(sac, i, start, end):
    """Where the band bends round the tip of the footplate, if that is in its way."""
    if sac.at is None or i not in sac.slices_of(sac.at[0]):
        return []
    _, tip, top = sac.at
    if tip <= min(start[0], end[0]) or end[1] > top:
        return []
    return [np.array([tip, top]), np.array([tip, top - sac.punch.plate_mm])]


def _hang(mesh, sac):
    """The band from the ligament round the footplate to the sac, sagging if slack."""
    half, rise = sac.shape.along_mm / 2, sac.rise
    for i, b in sac.hooked():
        start = np.array([b.x_mm, sac.shape.roof + rise[i]])
        end = sac.wall[i, 0, :2]
        way = np.stack([start, *_round(sac, i, start, end), end])
        reach = np.linalg.norm(np.diff(way, axis=0), axis=1).sum()
        t = np.linspace(0, len(way) - 1, 12)
        k = np.minimum(t.astype(int), len(way) - 2)
        line = way[k] + (t - k)[:, None] * (way[k + 1] - way[k])
        sag = math.sqrt(max(b.long_mm**2 - reach**2, 0)) / 2
        line[:, 0] += sag * np.sin(np.pi * np.linspace(0, 1, 12))
        points = np.stack(
            [np.c_[line, np.full(12, sac.z[i] + d)] for d in (-half, half)]
        )
        mesh.sheet(points, np.zeros((2, 12, 2)), BAND)


def _noise(random, shape, cells):
    """Smooth random numbers that repeat at the edges, about -1 to 1."""
    f = np.fft.rfft2(random.normal(size=shape))
    y = np.fft.fftfreq(shape[0])[:, None] * shape[0]
    x = np.fft.rfftfreq(shape[1])[None] * shape[1]
    f *= np.exp(-((y / cells[0]) ** 2) - (x / cells[1]) ** 2)
    v = np.fft.irfft2(f, shape)
    return v / (2 * v.std())


def _axes():
    """To the right in the picture, up in it, and where the camera looks."""
    up, turn = math.radians(UP_DEG), math.radians(ROUND_DEG)
    side = np.array([math.cos(turn), 0.0, math.sin(turn)])
    look = math.cos(up) * side - math.sin(up) * np.array([0.0, 1.0, 0.0])
    right = np.cross(look, [0.0, 0.0, -1.0])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(right, look), look])


def camera():
    """From a point by the robot's zero to a pixel, for an outside policy.

    q = axes (p - origin), column = size / 2 + focal q_x / q_z, row = size / 2 - focal
    q_y / q_z.
    """
    axes = _axes()
    return dict(
        origin_mm=(AIM_MM - AWAY_MM * axes[2]).tolist(),
        axes=axes.tolist(),
        focal_px=SIZE * AWAY_MM / SEES_MM,
        size_px=SIZE,
    )


class View:
    """A camera over one patient. Each picture is 360 x 360 x 3 bytes.

    The robot holds it. It knows the patient no better than the robot does: the real
    midline is `side_mm` and the real ligament `height_mm` away from the robot's zero.
    """

    def __init__(self, seed=0, side_mm=0.0, height_mm=0.0):
        self.aim = AIM_MM - [side_mm, height_mm, 0.0]
        random = np.random.default_rng([seed, 2])
        size = 512, 512  # of 32 mm each way
        # Vessels run where a smooth field crosses zero.
        lines = np.abs(_noise(random, size, (14, 9)))
        self.vessel = np.exp(-((lines / 0.05) ** 2)) * (
            _noise(random, size, (5, 5)) > -0.2
        )
        self.mottle = _noise(random, size, (30, 30))
        # The fibres of the ligament run along the spine, but never straight.
        fibre, wave = _noise(random, size, (80, 16)), _noise(random, size, (7, 12))
        i, j = np.mgrid[:512, :512]
        self.fibre = fibre[(i + np.rint(14 * wave).astype(int)) % 512, j]
        self.ridge = 16 * np.gradient(self.fibre, axis=0)  # per mm
        self.stain = _noise(random, size, (9, 9))  # paler and redder parts of it
        self.axes = _axes()

    def _skin(self, field, skin):
        """A texture at these places, to the nearest 1/16 mm."""
        k = np.floor(skin * 16).astype(int) % 512
        return field[k[:, 0], k[:, 1]]

    def _fine(self, field, skin):
        """The same, without steps between the points of the texture."""
        k = np.floor(16 * skin).astype(int)
        (u, v), (i, j), (m, n) = (16 * skin - k).T, k.T % 512, (k.T + 1) % 512
        one = field[i, j] * (1 - v) + field[i, n] * v
        two = field[m, j] * (1 - v) + field[m, n] * v
        return (one * (1 - u) + two * u)[:, None]

    def __call__(self, sac, punch_at=None, jaws="open", veil=None):
        mesh = build(sac, punch_at, jaws)
        at = np.concatenate(mesh.at)
        eye = self.aim + [0.0, sac.shape.roof, 0.0] - AWAY_MM * self.axes[2]
        q = (at - eye) @ self.axes.T
        zoom = SIZE * AWAY_MM / SEES_MM
        flat = np.c_[
            SIZE / 2 + zoom * q[:, 0] / q[:, 2], SIZE / 2 - zoom * q[:, 1] / q[:, 2]
        ]
        corner = np.ascontiguousarray(np.c_[flat, q[:, 2]])
        data = np.ascontiguousarray(
            np.c_[at, np.concatenate(mesh.normal), np.concatenate(mesh.skin)]
        )
        face = np.ascontiguousarray(np.concatenate(mesh.face), np.int32)
        depth = np.full(SIZE * SIZE, np.inf)
        label = np.full(SIZE * SIZE, -1, np.int32)
        out = np.zeros((SIZE * SIZE, 8))
        arrays = (a.ctypes.data for a in (depth, label, out))
        args = corner.ctypes.data, data.ctypes.data, 8, face.ctypes.data, len(face)
        _raster()(SIZE, SIZE, *args, *arrays)
        hit = np.flatnonzero(label >= 0)
        kinds = np.full(SIZE * SIZE, -1)
        kinds[hit] = np.concatenate(mesh.kind)[label[hit]]
        colour = np.zeros((SIZE * SIZE, 3))
        colour[hit] = self._shade(out[hit], kinds[hit], eye)
        if veil is not None:
            colour = self._cloud(colour, depth, *veil)
        # What is where in the last picture.
        self.places = out[:, :3].reshape(SIZE, SIZE, 3)
        self.kinds = kinds.reshape(SIZE, SIZE)
        colour = colour / (1 + 0.35 * colour)  # bright places keep their colour
        bytes_ = (255 * np.clip(colour, 0, 1) ** (1 / 2.2) + 0.5).astype(np.uint8)
        return bytes_.reshape(SIZE, SIZE, 3)

    def shown(self, sac):
        """Dura in the open jaws that the picture would show without blood, mm2."""
        self(sac, sac.at)
        row, tip, top = sac.at
        x, y, z = np.moveaxis(self.places, -1, 0)
        right = tip - sac.punch.rim_mm
        there = (self.kinds == DURA) & (x > right - sac.punch.bite_mm) & (x < right)
        there &= (y > top) & (np.abs(z - row) < sac.punch.wide_mm / 2)
        return round(float(there.sum()) * (SEES_MM / SIZE) ** 2, 3)

    def _shade(self, out, kind, eye):
        """Lit by the scope itself, from beside the lens."""
        at, normal, skin = out[:, :3], out[:, 3:6], out[:, 6:]
        size = np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        normal = normal / size
        view = eye - at
        far = np.linalg.norm(view, axis=1)
        view /= far[:, None]
        lamp = eye + 2.0 * self.axes[1] - at
        lamp /= np.linalg.norm(lamp, axis=1, keepdims=True)
        normal *= np.where((normal * view).sum(1) < 0, -1.0, 1.0)[:, None]
        colour = COLOURS[kind] ** 2.2
        # Wet tissue is never quite even.
        colour *= 1 + 0.10 * self._skin(self.mottle, skin)[:, None]
        places = (skin + d for d in (3.1, 7.7, 11.3))
        grain = np.stack([self._skin(self.mottle, d) for d in places], 1)
        normal = normal + BUMPY[kind][:, None] * grain
        # Vessels on the dura.
        on = np.flatnonzero(kind == DURA)
        red = 0.55 * self._fine(self.vessel, skin[on])
        colour[on] = colour[on] * (1 - red) + red * np.array([0.42, 0.06, 0.06])
        # Fibres of the ligament, which stand out a little.
        on = np.flatnonzero(kind == LIGAMENT)
        stain = self._skin(self.stain, skin[on])[:, None]
        mine = colour[on] * (1 + 0.05 * self._fine(self.fibre, skin[on]))
        mine += 0.35 * np.clip(stain, 0, 1) * (PALE - mine)
        mine += 0.25 * np.clip(-stain, 0, 1) * (RED - mine)
        colour[on] = mine
        steep = np.abs(normal[on, :1]) > 0.7
        side = np.where(steep, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        normal[on] -= RELIEF_MM * self._fine(self.ridge, skin[on]) * side
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        light = (AWAY_MM / far) ** 2
        flat = np.clip((normal * lamp).sum(1), 0, None)
        half = view + lamp
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        shine = np.clip((normal * half).sum(1), 0, None) ** GLOSS[kind]
        deep = DEEP[kind]
        lit = (deep + (1 - deep) * flat)[:, None] * colour
        lit = lit + (SHINE[kind] * shine)[:, None]
        return 0.85 * light[:, None] * lit

    def _cloud(self, colour, depth, through, glow):
        """Blood in the water takes light away with every mm and glows dark red."""
        t = np.asarray(through) ** (np.minimum(depth, 40.0) / AWAY_MM)[:, None]
        return colour * t + np.asarray(glow) * (1 - t)
