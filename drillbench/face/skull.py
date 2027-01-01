"""The skull under a face, so that the tissue over it is as thick as measured.

There is one skull, that of BodyParts3D. For each person it is bent smoothly until the
landmarks of the bone lie as deep under those of the skin as the mean of adults. The
eyes go to the eyes of the face. It is a plausible skull for that face, not anybody's.
"""

import numpy as np

from .shapes import ASSETS, UNIT
from .surface import Surface

MIDDLE = -0.5  # x of the midline of the archive, mm
# Means of adults, mm: Hona and Stephan 2023, doi.org/10.1007/s00414-023-03087-x
THICK = {
    "glabella": 5.5,
    "nasion": 6.0,
    "rhinion": 3.0,
    "subspinale": 13.5,
    "prosthion": 12.0,
    "infradentale": 13.5,
    "supramentale": 11.0,
    "pogonion": 11.0,
    "gnathion": 7.5,
    "menton": 7.0,
    "supraorbital": 7.0,
    "infraorbital": 6.5,
    "alar curve": 10.0,
    "upper canine": 10.5,
    "lower canine": 11.0,
    "gonion": 12.5,
    "zygion": 7.5,
    "upper molar": 26.0,
    "lower molar": 22.0,
    "mid ramus": 19.5,
    "mid jaw": 11.0,
}
# Where they are. On the skin of the mean face: mm to the left (or to the back) and
# below the top, seen from in front ("f") or from the left ("s"). On the skull: the same
# two axes, in the frame of the archive.
PLACES = {
    "glabella": ("f", (0, -88.3), (0, 1545)),
    "nasion": ("f", (0, -105.2), (0, 1531.5)),
    "rhinion": ("f", (0, -123.3), (1.2, 1512)),
    "subspinale": ("f", (0, -156.0), (0.5, 1475)),
    "prosthion": ("f", (0, -163.7), (0.5, 1467)),
    "infradentale": ("f", (0, -178.1), (0.5, 1446.5)),
    "supramentale": ("f", (0, -190.5), (0.5, 1441)),
    "pogonion": ("f", (0, -195.2), (0.5, 1430)),
    "gnathion": ("f", (0, -208.6), "front of the chin"),
    "menton": ("f", (0, -213.0), "under the chin"),
    "supraorbital": ("f", (27, -91.9), (30, 1546)),
    "infraorbital": ("f", (29, -122.9), (31, 1500)),
    "alar curve": ("f", (16.3, -146.9), (14, 1484)),
    "upper canine": ("f", (16, -161.9), (18, 1470)),
    "lower canine": ("f", (16, -186.9), (17, 1444)),
    "gonion": ("s", (-68, -184.9), (-103, 1450)),
    "zygion": ("s", (-78, -126.9), (-113, 1506)),
    "upper molar": ("s", (-114, -161.9), (-148, 1472)),
    "lower molar": ("s", (-112, -189.9), (-146, 1445)),
    "mid ramus": ("s", (-75, -167.4), (-110, 1467)),
    "mid jaw": ("s", (-103, -200.9), (-137, 1435)),
}
# The cartilage of the nose: place on the skin, place in the archive (x, y, z), depth.
NOSE = {
    "tip": (("f", 0, -142.0), (MIDDLE, -207.5, 1484), 4.0),
    "bridge": (("f", 0, -131.4), (MIDDLE, -199.0, 1499), 2.5),
    "wing": (("s", -146, -143.9), (14.0, -180.0, 1485), 2.5),
}
EAR = (
    ("s", -56, -128.9),
    (62.0, -84.0, 1503.0),
    (-14.0, 6.0, 0.0),
)  # the canal behind its flap
DOME, DOME_MM = np.array([MIDDLE, -75.0, 1535.0]), 5.5  # the scalp
LEAST = {"bone": 2.0, "cartilage": 1.7, "eye": 1.4}  # mm of tissue left everywhere


class Bend:
    """A smooth displacement of space that is almost exact at the given points."""

    def __init__(self, a, b, soft=1.0):
        self.a = np.asarray(a, float)
        n = len(a)
        k = np.linalg.norm(self.a[:, None] - self.a[None], axis=2) - soft * np.eye(n)
        one = np.c_[np.ones(n), self.a]
        m = np.block([[k, one], [one.T, np.zeros((4, 4))]])
        self.w = np.linalg.solve(
            m, np.r_[np.asarray(b, float) - self.a, np.zeros((4, 3))]
        )

    def __call__(self, p):
        p, out = np.asarray(p, float), []
        for q in np.array_split(p, len(p) // 20000 + 1):
            k = np.linalg.norm(q[:, None] - self.a[None], axis=2)
            out.append(q + k @ self.w[:-4] + np.c_[np.ones(len(q)), q] @ self.w[-4:])
        return np.concatenate(out)


class Skull:
    """The parts as they are in the archive."""

    def __init__(self, path=ASSETS / "skull.npz"):
        with np.load(path) as z:
            names = sorted({k[:-2] for k in z.files})
            self.parts = {
                n: (z[n + "/v"] * UNIT, z[n + "/f"].astype(int)) for n in names
            }
        self.bones = [n for n in names if self.kind(n) == "bone"]
        self.marks = self._marks()

    @staticmethod
    def kind(name):
        if name.endswith((" sclera", " cornea")):
            return "eye"
        return "cartilage" if "cartilage" in name else "bone"

    def joined(self, names=None, moved=None):
        """Parts in one mesh, with the number of the part of every triangle."""
        names = names or self.bones
        v, f, k, n = [], [], [], 0
        for i, name in enumerate(names):
            a, b = self.parts[name]
            v.append(a if moved is None else moved[name])
            f.append(b + n)
            k.append(np.full(len(b), i))
            n += len(a)
        return np.concatenate(v), np.concatenate(f), np.concatenate(k)

    def _marks(self):
        v, f, _ = self.joined()
        s = Surface(v, f)
        out = {}
        for name, (side, _, at) in PLACES.items():
            if isinstance(at, str):
                chin = v[(np.abs(v[:, 0] - MIDDLE) < 6) & (v[:, 2] < 1440)]
                low = chin[:, 2] if name == "menton" else chin[:, 1] + chin[:, 2]
                out[name, 1] = np.r_[MIDDLE, chin[low.argmin()][1:]]
                continue
            for hand in (1,) if side == "f" and abs(at[0]) < 2 else (1, -1):
                if side == "f":
                    start, way = [MIDDLE + hand * at[0], -400, at[1]], [0, 1, 0]
                else:
                    start, way = [hand * 200, at[0], at[1]], [-hand, 0, 0]
                t, _ = s.ray([start], way)
                out[name, hand] = np.array(start) + t[0] * np.array(way, float)
        i = np.arange(60) + 0.5
        z, turn = 1 - i / 60, 2.39996 * i
        r = np.sqrt(1 - z**2)
        way = np.c_[r * np.cos(turn), r * np.sin(turn), z]
        self.dome = DOME + (400 - s.ray(DOME + 400 * way, -way)[0][:, None]) * way
        return out

    def under(self, skin, down, spot, eyes):
        """The parts bent under the face `skin`.

        `down` is the way in at each of its vertices, and `spot(side, a, z, hand)` gives
        a place of the mean face on this one.
        """

        def deep(p, mm):
            q, h = skin.near(p)
            w = skin.weights(q, h)
            d = (down[skin.f[h]] * w[..., None]).sum(1)
            return q + mm * d / np.linalg.norm(d, axis=1, keepdims=True)

        a, b = [], []
        for (name, hand), at in self.marks.items():
            side, (x, z), _ = PLACES[name]
            a.append(at)
            b.append(deep(spot(side, x, z, hand), THICK[name])[0])
        for name, ((side, x, z), (i, j, k), mm) in NOSE.items():
            for hand in (1, -1) if name == "wing" else (1,):
                a.append([MIDDLE + hand * i if name == "wing" else i, j, k])
                b.append(deep(spot(side, x, z, hand), mm)[0])
        for i, hand in enumerate((1, -1)):
            ball = self.parts[("left" if hand > 0 else "right") + " sclera"][0]
            a.append(ball.mean(0))
            b.append(eyes[i])
            (side, x, z), (i, j, k), off = EAR
            a.append([MIDDLE + hand * i, j, k])
            b.append(spot(side, x, z, hand) + np.array(off) * [hand, 1, 1])
        a, b = np.array(a, float), np.array([np.ravel(x) for x in b])
        fit = [np.polyfit(a[:, i], b[:, i], 1) for i in range(3)]
        centre = np.array([0, b[-1][1] + 5, b[-1][2] + 30])
        way = (
            np.stack([np.polyval(k, self.dome[:, i]) for i, k in enumerate(fit)], 1)
            - centre
        )
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        top = centre + (400 - skin.ray(centre + 400 * way, -way)[0][:, None]) * way
        bend = Bend(np.r_[a, self.dome], np.r_[b, deep(top, DOME_MM)])
        out = {n: bend(v) for n, (v, _) in self.parts.items()}
        return self._sunk(skin, down, out)

    def _sunk(self, skin, down, parts):
        """Nothing hard may come out of the skin or right under it."""

        def depth(p):
            q, h = skin.near(p)
            w = skin.weights(q, h)
            d = (down[skin.f[h]] * w[..., None]).sum(1)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            return ((p - q) * d).sum(1), d, np.linalg.norm(p - q, axis=1) < 12

        for name, p in parts.items():
            kind = self.kind(name)
            if "tooth" in name or kind == "eye":
                continue
            for _ in range(3):
                mm, d, close = depth(p)
                low = close & (mm < LEAST[kind])
                p[low] += (LEAST[kind] - mm[low])[:, None] * d[low]
        for side in ("left", "right"):
            least = 99.0
            for name in (f"{side} sclera", f"{side} cornea"):
                mm, _, close = depth(parts[name])
                least = min(least, mm[close].min())
            back = np.array([0.0, max(0.0, LEAST["eye"] - least), 0.0])
            for name in (f"{side} sclera", f"{side} cornea"):
                parts[name] = parts[name] + back
        return parts
