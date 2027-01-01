"""A spine from boxes and ovals, to try the registration without anyone's CT."""

import numpy as np

from .match import Scan

LAST = 24  # L5


def spine(alike=False, spacing=1.5):
    """Five lumbar vertebrae and a sacrum. `alike`: all five are equal.

    They lie in water that ends before the back and the belly, on a table. Right, front
    and head are the directions of the axes.
    """
    shape = np.array([96, 88, 150])
    half = spacing * (shape - 1) / 2
    affine = np.diag([spacing] * 3 + [1.0])
    affine[:3, 3] = -half
    x, y, z = np.meshgrid(
        *(spacing * np.arange(n) - h for n, h in zip(shape, half)), indexing="ij"
    )
    hu = np.where(abs(y) < 54, 40.0, -1000.0)
    labels = np.zeros(shape, int)
    for n in range(5):
        k = 2 if alike else n
        wide, deep, high = 18 + 2.4 * k, 13 + 1.4 * k, 10 + 1.2 * k
        w = z - (68 - 33 * n)
        body = ((x / wide) ** 2 + ((y - 12) / deep) ** 2 < 1) & (abs(w) < high)
        canal = (x / 11) ** 2 + ((y + 10) / 9) ** 2 < 1
        arch = (abs(x) < 17) & (y < -4) & (y > -24) & (abs(w) < 7 + k) & ~canal
        spike = (abs(x) < 4) & (y < -20) & (y > -42 - k) & (abs(w + 4) < 5)
        side = (abs(x) < 32 + 2 * k) & (abs(y + 6) < 4) & (abs(w - 2) < 4) & ~canal
        bone = body | arch | spike | side
        rim = body & ((x / (wide - 3)) ** 2 + ((y - 12) / (deep - 3)) ** 2 > 1)
        hu[bone] = 350.0
        hu[rim | arch | spike] = 750.0
        labels[bone] = LAST - 4 + n
    if not alike:
        sacrum = (abs(x) < 40 + 0.5 * (z + 90)) & (abs(y + 2) < 12) & (z < -84)
        hu[sacrum & (labels == 0)] = 700.0
    hu[abs(y + 62) < 1.5] = 900.0
    return Scan(hu, labels, affine)
