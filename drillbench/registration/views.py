"""Places of an X-ray source and its detector. Millimetres in the patient's frame."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class View:
    """`corner` is the middle of the first pixel, `u` a column on and `v` a row on."""

    source: np.ndarray
    corner: np.ndarray
    u: np.ndarray
    v: np.ndarray
    columns: int
    rows: int

    @classmethod
    def from_matrix(cls, matrix, columns, rows, far=2000.0):
        """From a 3x4 projection of millimetres to (column, row, 1) times a scale.

        Every ray ends `far` away from the source, beyond the patient.
        """
        m = np.asarray(matrix, float)
        back = np.linalg.inv(m[:, :3])
        source = -back @ m[:, 3]
        # The third row grows away from the source if the patient has positive scales.
        scale = far / np.linalg.norm(back[:, 2])
        return cls(
            source,
            source + scale * back[:, 2],
            scale * back[:, 0],
            scale * back[:, 1],
            int(columns),
            int(rows),
        )

    @property
    def matrix(self):
        """3x4, from millimetres to (column, row, 1) times the depth in millimetres."""
        frame = np.stack([self.u, self.v, self.corner - self.source], axis=1)
        m = np.linalg.inv(frame)
        m = m / np.linalg.norm(m[2])
        return np.column_stack([m, -m @ self.source])

    def window(self, column, row, columns, rows, every=1):
        """Part of the picture from (column, row), `every` pixels taken together."""
        half = (every - 1) / 2
        return View(
            self.source,
            self.corner + self.u * (column + half) + self.v * (row + half),
            self.u * every,
            self.v * every,
            columns // every,
            rows // every,
        )

    def project(self, points):
        """Columns and rows at which points appear."""
        normal = np.cross(self.u, self.v)
        way = np.atleast_2d(points) - self.source
        reach = (self.corner - self.source) @ normal / (way @ normal)
        on = self.source + way * reach[:, None] - self.corner
        return np.stack([on @ a / (a @ a) for a in (self.u, self.v)], axis=1)

    def scale(self, point):
        """Pixels per millimetre at a point of the patient."""
        n = np.cross(self.u, self.v)
        near = (np.asarray(point) - self.source) @ n
        whole = (self.corner - self.source) @ n
        return float(whole / near / np.linalg.norm(self.u))

    def moved(self, turn_deg, source_mm, panel_mm):
        """The same pictures, if source and detector stood a little elsewhere."""
        middle = self.corner + self.u * (self.columns - 1) / 2
        middle = middle + self.v * (self.rows - 1) / 2
        about = 0.37 * self.source + 0.63 * middle  # roughly where the patient lies
        turn = Rotation.from_rotvec(np.radians(turn_deg)).as_matrix()
        u, v = turn @ self.u, turn @ self.v
        centre = about + turn @ (middle + panel_mm - about)
        return replace(
            self,
            source=about + turn @ (self.source + source_mm - about),
            corner=centre - u * (self.columns - 1) / 2 - v * (self.rows - 1) / 2,
            u=u,
            v=v,
        )


def carm(
    centre,
    angle_deg,
    tilt_deg=0.0,
    *,
    pixel_mm=0.388,
    size=768,
    source_mm=650.0,
    detector_mm=1020.0,
):
    """A C-arm around `centre`. Right, front, head are +x, +y, +z.

    0 degrees looks from the front to the back, 90 from right to left. The tilt leans
    the beam towards the head.
    """
    a, t = np.radians([angle_deg, tilt_deg])
    beam = np.array([-np.sin(a) * np.cos(t), -np.cos(a) * np.cos(t), np.sin(t)])
    up = np.array([0.0, 0.0, 1.0]) - beam * beam[2]
    up /= np.linalg.norm(up)
    side = np.cross(beam, up)
    source = np.asarray(centre, float) - beam * source_mm
    half = pixel_mm * (size - 1) / 2
    corner = source + beam * detector_mm - side * half + up * half
    return View(source, corner, side * pixel_mm, -up * pixel_mm, size, size)
