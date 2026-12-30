"""Small-deflection screening of the residual plate in a milling fixture.

The normal load is reduced to a disk with equal second radial moment.
The outer support comes from remaining connected material, not tool type.
An unresolved boundary does not trigger a simulated fracture.
"""

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import label


def critical_n(t, r, b, support, *, strength_mpa=134.0, nu=0.325):
    """Critical total transverse force for a circular patch of radius b.

    Units N, mm and MPa. The closed plate is built in around radius r.
    A partly open edge is approximated by span r and attached width 2r.
    """
    if (
        not all(map(math.isfinite, (t, r, b, strength_mpa, nu)))
        or t < 0
        or not 0 < b <= r
        or strength_mpa <= 0
        or not -1 < nu < 0.5
    ):
        raise ValueError("Invalid panel dimensions")
    if support == "edge":
        return strength_mpa * (2 * r) * t * t / (6 * r)
    if support != "clamped":
        raise ValueError("Unknown panel support")
    ratio = b / r
    centre = (1 + nu) * (math.log(1 / ratio) + 0.25 * ratio**2)
    rim = 1.0 - 0.5 * ratio**2
    return 2 * math.pi * strength_mpa * t * t / (3 * max(centre, rim))


def lens(r2, loads, h, radius):
    """Radius of a uniform-disk loading with this discrete second moment."""
    total = float(np.sum(loads))
    if total <= 0 or np.any(loads < 0) or h <= 0 or radius <= 0:
        raise ValueError("Invalid contact")
    return min(radius, math.sqrt(2 * (float(np.sum(r2 * loads)) / total + h * h / 6)))


def boundary(remaining, h, radius):
    """Connectivity of the footprint to the surrounding sheet."""
    if remaining.ndim != 2 or any(n % 2 != 1 for n in remaining.shape):
        raise ValueError("Expected an odd centred patch")
    x, y = (n // 2 for n in remaining.shape)
    if h * min(x, y) < radius:
        return "unknown"
    if not remaining[x, y]:
        return "open"
    i, j = np.ogrid[-x : x + 1, -y : y + 1]
    r2 = (i * i + j * j) * h * h
    # A closed disk must span every pixel of the outer ring. A disconnected
    # piece beyond an existing kerf does not count as a support.
    ring = (r2 >= radius**2) & (r2 < (radius + h) ** 2)
    groups, _ = label(remaining & (r2 < (radius + h) ** 2))
    linked = groups == groups[x, y]
    if not (linked & ring).any():
        return "island"
    if not linked[ring].all() or not linked[r2 < radius**2].all():
        return "edge"
    return "clamped"


@dataclass(frozen=True, slots=True)
class Section:
    thickness_mm: float
    radius_mm: float
    load_radius_mm: float
    support: str

    @classmethod
    def from_column(cls, fraction, h, radius, load_radius, support):
        fill = np.asarray(fraction)
        if h <= 0 or fill.ndim != 1 or not np.all((fill >= 0) & (fill <= 1)):
            raise ValueError("Invalid material fractions")
        return cls(float(h * fill.sum()), radius, load_radius, support)

    def threshold(self, strength_mpa=134.0):
        if self.support == "island":
            return 0.0
        if self.support in ("unknown", "open"):
            return math.inf
        return critical_n(
            self.thickness_mm,
            self.radius_mm,
            self.load_radius_mm,
            self.support,
            strength_mpa=strength_mpa,
        )

    def failed(self, force_n, strength_mpa=134.0):
        return bool(
            0 < self.thickness_mm <= self.radius_mm * 0.25
            and force_n > 0
            and force_n >= self.threshold(strength_mpa)
        )


@dataclass(slots=True)
class Break:
    section: Section
    load_n: float
    ix: tuple
    fraction: np.ndarray
    detached: np.ndarray


def breakthrough(stock, ix, take, delta, loads):
    """Screen the near-axis residual floor, after the proposed ordinary cut.

    Project along the vertical fixture axis only. A crop boundary is unknown
    rather than free space. Shells that extend to the edge cannot fail here.
    """
    h = stock.h
    radius = stock.mill.radius
    r2 = delta[:, 0] ** 2 + delta[:, 1] ** 2
    below = (take > 0) & (delta[:, 2] < 0) & (loads > 0)
    central = below & (r2 <= h * h * 0.5 + 1.0e-12)
    if not central.any():
        return None
    nearest = int(np.argmin(np.where(central, delta[:, 2], np.inf)))
    x, y, k = (i[nearest] for i in ix)
    first = stock.base[x, y, k]
    if first <= 0 or (k - first) * h > radius:
        return None
    last = stock.roof[x, y, k]
    if last <= first:
        return None
    mid = (ix[0] == x) & (ix[1] == y) & (ix[2] >= first) & (ix[2] < last)
    column = 1.0 - stock.wear[x, y, first:last]
    column[ix[2][mid] - first] -= take[mid]
    if h * column.sum() > radius * 0.25:
        return None
    width = math.ceil(radius / h) + 1
    if (
        x < width
        or y < width
        or x + width >= stock.shape[0]
        or y + width >= stock.shape[1]
    ):
        return None
    load = float(loads[below].sum())
    footprint = lens(r2[below], loads[below], h, radius)
    sl = (
        slice(x - width, x + width + 1),
        slice(y - width, y + width + 1),
        slice(first, last),
    )
    remaining = stock.solid[sl] * (1.0 - stock.wear[sl])
    rel = tuple(a - o for a, o in zip(ix, (x - width, y - width, first)))
    valid = np.logical_and.reduce(
        [(a >= 0) & (a < n) for a, n in zip(rel, remaining.shape)]
    )
    idx = tuple(a[valid] for a in rel)
    remaining[idx] -= take[valid]
    np.maximum(remaining, 0.0, out=remaining)
    support = boundary(remaining[:, :, 0] > 1e-9, h, radius)
    assessment = Section.from_column(
        np.maximum(column, 0.0), h, radius, footprint, support
    )
    stock.last_panel = assessment
    if not assessment.failed(load, stock.mill.strength_mpa):
        return None
    # Bound the fracture patch by the loaded footprint and the radius
    # where spherical sag equals the residual central thickness. Resolve
    # a fractional rim rather than losing or gaining an entire ring.
    thickness = assessment.thickness_mm
    span = min(footprint, math.sqrt(thickness * (2 * radius - thickness)))
    grid = np.arange(-width, width + 1, dtype=float) * h
    fraction = np.zeros(remaining.shape[:2])
    nodes = (np.arange(12) + 0.5) / 12.0 - 0.5
    r2 = (grid[:, None] + nodes * h) ** 2
    fraction[:] = np.mean(
        r2[:, None, :, None] + r2[None, :, None, :] <= span**2, axis=(2, 3)
    )
    patch = (
        (fraction > 0)
        & (remaining[:, :, 0] > 1e-9)
        & (h * remaining.sum(2) <= 2 * thickness + h)
    )
    component, _ = label(patch)
    centre = component[width, width]
    if not centre:
        return None
    failed = (fraction * (component == centre))[:, :, None] * remaining
    j = np.nonzero(failed)
    hits = tuple(a + b for a, b in zip(j, (x - width, y - width, first)))
    detached = np.zeros(len(take))
    detached[valid] = failed[idx]
    return Break(assessment, load, hits, failed[j], detached)
