"""Soft phantom around and below the lamina block, specimen frame in mm.

The liquid grid and the endoscope picture use the same shape, so nothing is
drawn that the water does not meet. The phantom is rigid. It is neither cut
nor pressed in, and touching what lies below the bone ends an episode.
"""

from dataclasses import dataclass

import numpy as np

from ..transfer.scene import part
from .current import SHAFT
from .facies import DURA, FLAVUM, MUSCLE
from .lamina import RADIUS, TOP

HALF = (4.0, 5.0)  # of the block, along x and y
GAPS = {"ligament": 1.6, "dura": 0.6}  # below the inner surface, assumptions
CHAMBER_MM = 8.0  # depth of the liquid below the outer surface
REACH = 11.0  # of the drawn phantom, beyond the field of view
STEP = 0.2
TAGS = {"ligament": FLAVUM, "dura": DURA}


def _wave(x, y):
    """Smooth, fixed unevenness between -1 and 1."""
    a = np.sin(1.7 * x + 0.6 * y + 0.4) + np.sin(-0.7 * x + 1.9 * y + 2.1)
    b = np.sin(3.1 * x - 1.3 * y + 1.2) + np.sin(1.1 * x + 3.7 * y + 0.3)
    return (a + 0.6 * b) / 3.2


def rim(x, y):
    """Height of the surrounding tissue. It laps over the edge of the bone."""
    out = np.maximum(np.abs(x) - HALF[0], np.abs(y) - HALF[1])
    wave = _wave(x, y)
    rise = np.clip((out + 0.75 + 0.25 * wave) / 1.1, 0.0, 1.0)
    rise = rise * rise * (3.0 - 2.0 * rise)
    return -0.12 + rise * (0.56 + 0.22 * wave)


def _inner(x, y):
    return (np.abs(x) < HALF[0] - 1.0) & (np.abs(y) < HALF[1] - 1.0)


@dataclass(frozen=True, slots=True)
class Phantom:
    thickness_mm: float
    below: str

    def __post_init__(self):
        if self.below not in GAPS or self.floor_mm > CHAMBER_MM:
            raise ValueError("Unknown tissue or no room for it below the bone")

    @property
    def floor_mm(self):
        """Depth of the surface that must not be reached."""
        return self.thickness_mm + GAPS[self.below]

    def cells(self, box):
        """Solid cells of the phantom on a liquid grid."""
        x, y, z = box.xyz
        around = (z < rim(x, y)) & ~_inner(x, y)
        return around | (z < -self.floor_mm + 1.0e-6)

    def space(self, box):
        """Liquid cells between the bone and what lies below it."""
        x, y, z = box.xyz
        return (z < -self.thickness_mm) & ~self.cells(box) & (z > -CHAMBER_MM)

    def parts(self):
        """The same two surfaces for the camera."""
        n = round(2 * REACH / STEP) + 1
        line = np.linspace(-REACH, REACH, n)
        x, y = np.meshgrid(line, line, indexing="ij")
        # Below the bone the sheet ends at the closed sides of the space.
        return [
            _sheet(x, y, rim(x, y), ~_inner(x, y), MUSCLE),
            _sheet(
                x, y, np.full_like(x, -self.floor_mm), _inner(x, y), TAGS[self.below]
            ),
        ]

    def scene(self):
        """The two surfaces for the lit picture. The lower one bends up to the
        bone where the space ends, so that no gap shows through an opening."""
        n = round(2 * REACH / STEP) + 1
        line = np.linspace(-REACH, REACH, n)
        x, y = np.meshgrid(line, line, indexing="ij")
        out = np.maximum(np.abs(x) - HALF[0], np.abs(y) - HALF[1]) + 1.0
        rise = np.clip((out + 0.6) / 0.6, 0.0, 1.0)
        rise = rise * rise * (3.0 - 2.0 * rise)
        floor = rise * (GAPS[self.below] + 0.15) - self.floor_mm
        return [
            _sheet(x, y, rim(x, y), ~_inner(x, y), MUSCLE),
            _sheet(x, y, floor, out < 0.3, TAGS[self.below]),
        ]

    def touched(self, tip):
        """The first contact of a burr centre path with the phantom, or None."""
        x, y, z = np.asarray(tip, float).reshape(-1, 3).T
        deep = z - RADIUS <= -self.floor_mm
        return int(np.argmax(deep)) if deep.any() else None

    @staticmethod
    def aside(tip):
        """Burr or shaft beyond the bone at the height of the surrounding tissue."""
        x, y, z = np.asarray(tip, float).reshape(-1, 3).T
        top = 0.8
        reach = np.where(
            z <= top,
            RADIUS,
            np.sqrt(np.maximum(0.0, RADIUS**2 - np.maximum(0.0, z - top) ** 2)),
        )
        reach = np.where(z - RADIUS < top, np.maximum(reach, SHAFT), 0.0)
        over = np.maximum(np.abs(x) - HALF[0], np.abs(y) - HALF[1]) + reach
        hit = (z - RADIUS < top) & (over > 0.4)
        return int(np.argmax(hit)) if hit.any() else None


def _sheet(x, y, z, use, tag):
    n, m = x.shape
    i = np.arange(n * m).reshape(n, m)
    cell = use[:-1, :-1] | use[1:, :-1] | use[1:, 1:] | use[:-1, 1:]
    a, b, c, d = i[:-1, :-1][cell], i[1:, :-1][cell], i[1:, 1:][cell], i[:-1, 1:][cell]
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    return part(np.stack((x, y, z), axis=-1).reshape(-1, 3) + TOP, faces, tag)
