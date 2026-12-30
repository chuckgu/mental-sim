"""Two electrical tips and a finite inventory of water.

Closure is a prescribed height of the synthetic contact, measured from the
bottom of the sphere. The geometry is not a model of a named instrument.
"""

from dataclasses import dataclass
import math
from types import MappingProxyType
import numpy as np

from .rf_media import DRY_RATIO, LATENT_J_MG, Tissue, PROPERTIES
from .window import PROBE, SHANK

INTERVAL = 0.020
SHELL_MM = 0.6
# Mass fractions assumed for the fresh, stationary bench material.
HYDRATION = MappingProxyType(
    {
        Tissue.WATER: 1.0,
        Tissue.BLOOD: 0.8,
        Tissue.VESSEL: 0.68,
        Tissue.LIGAMENT: 0.65,
        Tissue.NERVE: 0.65,
        Tissue.DURA: 0.70,
        Tissue.FAT: 0.15,
        Tissue.CORTICAL: 0.12,
        Tissue.CANCELLOUS: 0.30,
    }
)


def reserve(labels, pitch_mm):
    """Available latent heat in joules, excluding the moving saline."""
    if (
        not math.isfinite(pitch_mm)
        or pitch_mm <= 0
        or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels >= len(Tissue)))
    ):
        raise ValueError("Invalid tissue or pitch")
    table = np.zeros(len(Tissue))
    for t, f in HYDRATION.items():
        table[t] = PROPERTIES[t].density * 1.0e-3 * pitch_mm**3 * f * LATENT_J_MG
    return table[labels]


@dataclass(frozen=True, slots=True)
class Tip:
    shape: str
    closure_mm: float

    def __post_init__(self):
        if self.shape not in ("coaxial", "split") or not 0 <= self.closure_mm <= PROBE:
            raise ValueError("Invalid terminal or contact height")


@dataclass(frozen=True, slots=True)
class Layout:
    labels: np.ndarray
    metal: np.ndarray
    tool: np.ndarray
    wrapped: np.ndarray
    wet: np.ndarray


def layout(material, axes, tip):
    """Rasterize on axes relative to the tip centre. A solid takes priority."""
    if (
        material.shape != tuple(map(len, axes))
        or material.ndim != 3
        or material.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid electrode domain")
    x, y, z = np.ix_(*axes)
    rr = x * x + y * y
    d2 = rr + z * z
    low = d2 <= PROBE * PROBE
    shaft = (rr < SHANK * SHANK) & (z >= PROBE)
    free = material == 0
    tool = free & (low | shaft)
    metal = np.zeros(material.shape, dtype=np.int8)
    if tip.shape == "split":
        metal[tool & low & (x > 0.17)] = 1
        metal[tool & low & (x < -0.17)] = -1
    else:
        metal[tool & (z <= 0.35)] = 1
        metal[tool & shaft & (z <= 2.60)] = -1
    open_volume = free & ~tool
    wrapped = np.zeros_like(free)
    if tip.closure_mm > 0:
        wrapped = (
            open_volume
            & (d2 <= (PROBE + SHELL_MM) ** 2)
            & (z <= tip.closure_mm - PROBE)
        )
    tissue = material.copy()
    tissue[wrapped] = Tissue.LIGAMENT
    return Layout(tissue, metal, tool, wrapped, open_volume & ~wrapped)


def subgrid(labels, axes, h, factor):
    """Refine materials by volume without changing the milled or cut specimen."""
    if (
        not isinstance(factor, int)
        or factor <= 0
        or not math.isfinite(h)
        or h <= 0
        or labels.ndim != 3
        or labels.shape != tuple(map(len, axes))
    ):
        raise ValueError("Invalid subdivision")
    if factor == 1:
        return labels, axes
    centroids = (np.arange(factor) + 0.5) * h / factor - 0.5 * h
    fine = tuple((c[:, None] + centroids).ravel() for c in axes)
    cells = labels.repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)
    return cells, fine


def coarsen(field, factor):
    """Sum extensive quantities. Do not interpolate the power density."""
    if (
        field.ndim != 3
        or not isinstance(factor, int)
        or factor <= 0
        or any(n % factor for n in field.shape)
    ):
        raise ValueError("No exact projection to parent cells")
    if factor == 1:
        return field
    shape = tuple(k for n in field.shape for k in (n // factor, factor))
    return field.reshape(shape).sum(axis=(1, 3, 5))


def warmed(labels, sigma, temperature, dry):
    """2% per kelvin relative to 25 °C. Preserve the 37 °C IT'IS anchor."""
    if (
        labels.shape != temperature.shape
        or labels.shape != dry.shape
        or sigma.shape != labels.shape
        or dry.dtype != bool
        or not np.isfinite(temperature).all()
    ):
        raise ValueError("Temperature or dry map is not registered")
    fac = (1.0 + 0.02 * np.clip(temperature - 25.0, 0.0, 75.0)) / 1.24
    ratio = np.where(labels == 0, 1.0, fac)
    return sigma * np.where(dry, DRY_RATIO, ratio)


def flash(proposed_c, cap_j_k, available_j, spent_j):
    """Consume only local latent heat. Dry sensible heat remains in the cell."""
    for a in (proposed_c, cap_j_k, available_j, spent_j):
        if a.shape != proposed_c.shape or not np.isfinite(a).all():
            raise ValueError("Misaligned or non-finite inventory")
    left = available_j - spent_j
    if np.any((cap_j_k <= 0) | (spent_j < 0) | (left < 0)):
        raise ValueError("Invalid phase inventory")
    over = np.maximum(proposed_c - 100.0, 0.0)
    consume = np.minimum(over * cap_j_k, left)
    return proposed_c - consume / cap_j_k, consume


class Refresh:
    """Reset on power off. Refresh immediately after geometry or dryness changes."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.last = -math.inf

    def due(self, t, key, changed):
        return changed or key != self.key or t - self.last >= INTERVAL - 1.0e-12

    def record(self, t, key):
        if not math.isfinite(t) or t < self.last or key is None:
            raise ValueError("Invalid field update")
        self.key = key
        self.last = t


@dataclass(frozen=True, slots=True)
class LocalGrid:
    """Parent faces define the electrical subdomain and its energy projection."""

    region: tuple
    axes: tuple
    material: np.ndarray
    factor: int
    pitch_mm: float

    @classmethod
    def at(cls, fixture, centre, *, factor=1, half_mm=3.0, bottom=None, top=None):
        # For the independent verification only, allow prescribed axial
        # planes in place of the symmetric local extent.
        x, y, _ = fixture.box.xyz
        coords = (x.ravel(), y.ravel(), fixture.z)
        if not math.isfinite(half_mm) or half_mm <= 0:
            raise ValueError("Invalid local electrical extent")
        region = []
        axes = []
        for axis, (q, zero) in enumerate(zip(coords, centre, strict=True)):
            start, end = zero - half_mm, zero + half_mm
            if axis == 2:
                if bottom is not None:
                    start = bottom
                if top is not None:
                    end = top
            first = int(np.searchsorted(q, start, side="left"))
            limit = int(np.searchsorted(q, end, side="right"))
            if not (0 <= first < limit <= len(q)):
                raise ValueError("Missing source domain")
            region.append(slice(first, limit))
            axes.append(q[first:limit] - zero)
        area = tuple(region)
        pitch = fixture.box.pitch
        material, fine = subgrid(fixture.labels[area], tuple(axes), pitch, factor)
        return cls(area, fine, material, factor, pitch / factor)

    def expand(self, data):
        coarse = np.asarray(data)[self.region]
        if self.factor == 1:
            return coarse
        for axis in range(3):
            coarse = coarse.repeat(self.factor, axis)
        return coarse

    def position(self, indices):
        if self.factor != 1:
            raise ValueError("A thermal probe must be measured on its native grid")
        result = tuple(
            q - portion.start for q, portion in zip(indices, self.region, strict=True)
        )
        if not all(
            0 <= q < n for q, n in zip(result, self.material.shape, strict=True)
        ):
            raise ValueError("Probe outside the local patch")
        return result
