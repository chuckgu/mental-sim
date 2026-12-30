"""Irreversible injury on two synthetic vessel rims beneath the prepared window."""

from dataclasses import dataclass
import math
import numpy as np
from ..engine import wp
from .ligament import HEAD, SCALE, Insert, OpenEnds


class Vessels(Insert):
    """A branch needs both a wet hydraulic face and a patent vessel."""

    def __init__(self):
        super().__init__()
        self._open = np.ones(2, dtype=bool)
        self._patency = np.ones(2)

    @property
    def patency(self):
        return self._patency.copy()

    def _connect(self):
        c = self.tissue.circuit
        seal = 1.0 - self._open * self._patency
        if np.any(seal != c.seal[self.feed]):
            c.seal[self.feed] = seal
            c.solve()

    def expose(self, enabled):
        wet = np.asarray(enabled, float)
        if wet.shape != (2,) or not np.all((wet == 0.0) | (wet == 1.0)):
            raise ValueError("Expected two valves")
        self._open = wet.astype(bool)
        self._connect()

    def attenuate(self, remaining):
        a = np.asarray(remaining, dtype=np.float64)
        if a.shape != (2,) or not np.all((a >= 0) & (a <= self._patency + 1e-14)):
            raise ValueError("Invalid survival or reversal of thermal damage")
        self._patency = np.minimum(a, self._patency)
        self._connect()

    def unloaded(self):
        """Counterfactual at zero gauge with the tool removed, in mL/min.

        Re-solve Kirchhoff's equations on a separate state. Pressure relief
        changes how the shared branch feeds the two outlets. Neither the
        current wet-face gates nor this read may seal or reopen the live graph.
        """
        c = OpenEnds(self.tissue.p)
        c.gap[:] = self.tissue.circuit.gap
        c.seal[self.feed] = 1.0 - self._patency
        c.solve()
        if abs(c.out[self.feed].sum() - c.rate) > 1.0e-10 or c.balance > 1.0e-10:
            raise RuntimeError("Unbalanced pressure release")
        return HEAD * (SCALE * c.out[self.feed])


@dataclass(frozen=True, slots=True)
class Ring:
    """Project a circular circumference onto the exposed superior sheet."""

    indices: np.ndarray
    weights: np.ndarray
    offset_mm: float
    shape: tuple

    @classmethod
    def map(cls, box, sheet, sites, *, radius_mm=0.24):
        mask = np.asarray(sheet)
        sites = np.asarray(sites, float)
        if (
            mask.shape != box.shape
            or mask.dtype != np.bool_
            or sites.shape != (2, 3)
            or not np.all(np.isfinite(sites))
            or not 0 < radius_mm <= 0.5
        ):
            raise ValueError("Invalid vessel or sheet geometry")
        top = np.argwhere(mask[:, :, :-1] & ~mask[:, :, 1:])
        if not len(top):
            raise ValueError("No sheet")
        xyz = box.lower + box.pitch * (top - np.array([0.5, 0.5, 0.0]))
        # The synthetic seam lies on x=0. The two supply arms are on
        # the negative-x bank, even if the opposite lip lies closer.
        angle = np.arange(64) * math.tau / 64
        arc = radius_mm * np.column_stack((np.cos(angle), np.sin(angle), np.zeros(64)))
        mapped = []
        far = 0.0
        for point in sites:
            on_bank = np.flatnonzero(xyz[:, 0] * point[0] > 0.0)
            if not on_bank.size:
                raise ValueError("Missing supply side")
            distances = np.linalg.norm(
                (point + arc)[:, None, :] - xyz[on_bank][None, :, :], axis=2
            )
            far = max(far, float(np.min(distances, axis=1).max()))
            cells, count = np.unique(
                on_bank[distances.argmin(axis=1)], return_counts=True
            )
            if far > 0.55:
                raise ValueError("Vessel too far from the represented sheet")
            mapped.append((top[cells], count / len(angle)))
        m = max(len(c) for c, w in mapped)
        index = np.zeros((2, m, 3), dtype=np.int32)
        weights = np.zeros((2, m))
        for i, (c, w) in enumerate(mapped):
            index[i, : len(c)] = c
            weights[i, : len(w)] = w
        index.flags.writeable = weights.flags.writeable = False
        return cls(index, weights, far, box.shape)

    def remaining(self, omega):
        a = np.asarray(omega)
        if a.shape != self.shape or not np.all((a >= 0.0) & np.isfinite(a)):
            raise ValueError("Invalid damage field")
        return (self.weights * np.exp(-a[tuple(self.indices.transpose(2, 0, 1))])).sum(
            axis=1
        )


@wp.kernel
def _sample(
    cell: wp.array2d(dtype=wp.vec3i),
    weight: wp.array2d(dtype=wp.float64),
    omega: wp.array3d(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    left = wp.float64(0.0)
    for j in range(cell.shape[1]):
        p = cell[i, j]
        left += weight[i, j] * wp.exp(-omega[p[0], p[1], p[2]])
    out[i] = left


class Readout:
    """Two numbers in deterministic circumferential order, not a grid download."""

    def __init__(self, ring, *, shift, device=None):
        if type(shift) is not int or shift < 0:
            raise ValueError("Invalid thermal grid padding")
        cells = ring.indices.copy()
        cells[:, :, 2] += shift
        self.shape = (*ring.shape[:2], ring.shape[2] + shift)
        self.cells = wp.array(cells, dtype=wp.vec3i, device=device)
        self.weight = wp.array(ring.weights.copy(), dtype=wp.float64, device=device)
        self.out = wp.zeros(2, dtype=wp.float64, device=device)

    def sample(self, omega):
        if omega.shape != self.shape or omega.device != self.out.device:
            raise ValueError("Vessel and temperature grids do not coincide")
        wp.launch(
            _sample,
            2,
            inputs=[self.cells, self.weight, omega, self.out],
            device=omega.device,
        )
        return self.out.numpy().copy()
