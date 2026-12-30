"""Isolate one synthetic spring structure without changing legacy dynamics."""

from dataclasses import dataclass

import numpy as np

from ..layers.patch import Patch

NAMES = ("dura", "nerve", "ligament", "muscle")


@dataclass(frozen=True, slots=True)
class Tissue:
    name: str
    rest: np.ndarray
    fixed: np.ndarray
    props: np.ndarray
    edges: np.ndarray
    spring: np.ndarray

    def touch_z(self, radius_mm):
        if not np.isfinite(radius_mm) or radius_mm <= 0:
            raise ValueError("Invalid spherical tip")
        h2 = (radius_mm + self.props[:, 1]) ** 2 - (self.rest[:, :2] ** 2).sum(axis=1)
        ok = h2 >= 0
        if not np.any(ok):
            raise ValueError("The tool does not cover the mesh")
        return float(np.max(self.rest[ok, 2] + np.sqrt(h2[ok])))


def specimen(name):
    """Use a local frame centered over the target at the axial midpoint."""
    tag = NAMES.index(name)
    if name == "muscle":
        # Same procedural mesh as the old paired flanks with zero CT shift.
        patch = Patch.__new__(Patch)
        patch.code = "isolated"
        patch.center = np.zeros(3)
        patch.shift = 0.0
        patch._build(1.0, True, flanks=True)
    else:
        patch = Patch.under_window()
    keep = patch.tags == tag
    if name == "muscle":
        keep &= patch.rest[:, 0] > 0
    axes = (1.52, -2.13, 0.0, 4.44)
    points = patch.rest[keep].copy()
    points[:, 0] -= axes[tag]
    local = np.full(len(keep), -1, dtype=np.int32)
    local[keep] = np.arange(keep.sum())
    connected = keep[patch.edges]
    if np.any(connected[:, 0] != connected[:, 1]):
        raise ValueError("The selected test would break a spring")
    use = connected[:, 0]
    return Tissue(
        name,
        np.ascontiguousarray(points),
        patch.fixed[keep].copy(),
        np.ascontiguousarray(patch.props[keep]),
        np.ascontiguousarray(local[patch.edges[use]]),
        np.ascontiguousarray(patch.spring[use]),
    )
