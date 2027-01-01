"""Faces of different people, from the public domain shapes of MakeHuman.

A face is the mean shape plus weighted offsets, on the same vertices for everybody. So a
place on the skin of one person is the same place on another. Axes: x to the left of the
person, y to the back, z up, in mm.
"""

from functools import cached_property
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ASSETS = Path(__file__).resolve().parents[2] / "assets/face"
UNIT = 0.01  # mm per unit of a stored position
GROUPS = ("african", "asian", "caucasian")  # the names of the makers of the shapes
SHUT = {"eye-left-closure": 1.0, "eye-right-closure": 1.0}


def refine(faces, n):
    """One step of Catmull and Clark: finer quads, their vertices as shares of `n`."""
    faces = np.asarray(faces)
    m = len(faces)
    ends = np.sort(np.stack([faces, np.roll(faces, -1, 1)], -1).reshape(-1, 2), 1)
    edges, which, count = np.unique(
        ends, axis=0, return_inverse=True, return_counts=True
    )
    which = which.reshape(faces.shape)
    k = len(edges)

    def shares(rows, columns, values, size):
        values = np.broadcast_to(values, np.shape(rows))
        return sp.csr_matrix(
            (np.ravel(values), (np.ravel(rows), np.ravel(columns))), size
        )

    rows = np.repeat(np.arange(m)[:, None], 4, 1)
    face = shares(rows, faces, 0.25, (m, n))
    middle = shares(np.repeat(np.arange(k)[:, None], 2, 1), edges, 0.5, (k, n))
    inner = count == 2
    about = shares(which, rows, 1.0, (k, m)) @ face
    point = (
        sp.diags(np.where(inner, 0.5, 1.0)) @ middle + sp.diags(inner * 0.25) @ about
    )

    valence = np.bincount(faces.ravel(), minlength=n).astype(float)
    sides = np.bincount(edges.ravel(), minlength=n).astype(float)
    one = 1 / np.maximum(valence, 1)
    mean_face = sp.diags(one) @ shares(faces, rows, 1.0, (n, m)) @ face
    at_edge = shares(edges, np.repeat(np.arange(k)[:, None], 2, 1), 1.0, (n, k))
    mean_edge = sp.diags(1 / np.maximum(sides, 1)) @ at_edge @ middle
    new = sp.diags(one) @ mean_face + sp.diags(2 * one) @ mean_edge
    new = new + sp.diags(1 - 3 * one)
    rim = np.zeros(n, bool)
    rim[edges[~inner]] = True
    outer = at_edge[:, ~inner]
    along = sp.diags(0.5 / np.maximum(np.asarray(outer.sum(1)).ravel(), 1)) @ outer
    border = sp.diags(rim * 0.5) + along @ middle[~inner]
    new = sp.diags(~rim * 1.0) @ new + border
    e, f = which + n, np.arange(m) + n + k
    finer = [np.stack([faces[:, i], e[:, i], f, e[:, i - 1]], 1) for i in range(4)]
    return np.concatenate(finer), sp.vstack([new, point, face]).tocsr()


def triangles(quads):
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


class Shapes:
    def __init__(self, path=ASSETS / "shapes.npz"):
        with np.load(path) as z:
            self.mean = z["mean"] * UNIT
            self.coarse = z["quads"].astype(int)
            self.eyes = z["eyes"] * UNIT  # middle of the eyeballs, left and right
            self.names = [str(x) for x in z["names"]]
            self.offsets = z["offsets"] * (UNIT * z["scale"][:, None, None])
            self.eye_offsets = z["eye_offsets"] * (UNIT * z["scale"][:, None, None])

    @cached_property
    def _fine(self):
        quads, first = refine(self.coarse, len(self.mean))
        quads, second = refine(quads, first.shape[0])
        return quads, (second @ first).tocsr()

    @property
    def quads(self):
        return self._fine[0]

    @cached_property
    def faces(self):
        return triangles(self.quads)

    def shares(self, female, age, mix, muscle, weight, more):
        """What each stored offset counts for."""
        out = {}

        def add(name, value):
            if value:
                out[name] = out.get(name, 0.0) + value

        def steps(x):
            return {"min": max(-x, 0), "average": 1 - abs(x), "max": max(x, 0)}

        for sex, a in (("female", female), ("male", 1 - female)):
            for years, b in (("young", 1 - age), ("old", age)):
                for m, c in steps(muscle).items():
                    for w, d in steps(weight).items():
                        add(
                            f"universal-{sex}-{years}-{m}muscle-{w}weight",
                            a * b * c * d,
                        )
                for group, c in zip(GROUPS, mix):
                    add(f"{group}-{sex}-{years}", a * b * c)
        for name, value in (more or {}).items():
            if name not in self.names and name + "-incr" in self.names:
                name += "-incr" if value >= 0 else "-decr"
                value = abs(value)
            add(name, value)
        return out

    def face(
        self,
        female=0.5,
        age=0.2,
        mix=(1 / 3, 1 / 3, 1 / 3),
        muscle=0.0,
        weight=0.0,
        more=SHUT,
    ):
        """Skin and eyes of a person.

        `age` goes from 0 (young) to 1 (old), `muscle` and `weight` from -1 to 1, and
        `mix` weighs the three groups of shapes. `more` adds single offsets by name.
        """
        v, eyes = self.mean.copy(), self.eyes.copy()
        for name, value in self.shares(female, age, mix, muscle, weight, more).items():
            i = self.names.index(name)
            v += value * self.offsets[i]
            eyes += value * self.eye_offsets[i]
        return self._fine[1] @ v, eyes
