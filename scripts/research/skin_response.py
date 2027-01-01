"""Unit-energy thermal responses for comparison to independent measurements.

Use the same finite-volume steps as Laser. Linear superposition applies to
temperatures with coefficients frozen throughout a test, never to damage.
"""

import math
from dataclasses import dataclass
import numpy as np
from drillbench.engine import wp


class Source:
    """Convert a positive MC column or extruded section to the heat ledger."""

    resolved = None

    def __init__(self, joules, device):
        if not np.isfinite(joules).all() or joules.max() <= 0 or joules.min() < 0:
            raise ValueError("Expected a nonnegative deposition field")
        self.shape = joules.shape
        self.quantum_j = float(joules.max()) / (1 << 35)
        data = np.rint(joules / self.quantum_j).astype(np.int64)
        self.quanta = wp.array(data.ravel(), dtype=wp.int64, device=device)
        self.absorbed_j = float(data.sum(dtype=np.float64) * self.quantum_j)


def record(heat, duration_s, bath, indices, source=None, *, steps=None):
    """Collect temperatures at midpoints of individual finite-volume steps."""
    n = steps if steps is not None else max(12, math.ceil(duration_s / heat.dt))
    dt = duration_s / n
    if dt > heat.dt:
        raise ValueError("Time grid must resolve every internal step")
    idx = np.asarray(indices, np.int32)
    index = wp.array(idx, dtype=int, device=heat.device)
    buf = wp.empty((n + 1, len(idx)), dtype=float, device=heat.device)

    def read(i):
        wp.launch(
            _select,
            dim=len(idx),
            inputs=[index, heat.t, buf, i],
            device=heat.device,
            record_tape=False,
        )

    read(0)
    for i in range(n):
        heat.advance(dt, bath=bath, light=source, integrate=False, fraction=1.0 / n)
        read(i + 1)
    values = buf.numpy()
    return heat.initial_c + 0.5 * (values[1:] + values[:-1]), np.full(n, dt)


@wp.kernel
def _select(
    idx: wp.array(dtype=int),
    x: wp.array(dtype=float),
    out: wp.array2d(dtype=float),
    step: int,
):
    i = wp.tid()
    out[step, i] = x[idx[i]]


@dataclass
class Response:
    reference_c: np.ndarray
    slope: np.ndarray
    dt: np.ndarray
    law: object

    def maximum(self, fluence):
        return float((self.reference_c + fluence * self.slope).max())

    def omega(self, fluence):
        t = self.reference_c + fluence * self.slope
        return self.dt @ self.law.rate(t)

    def threshold(self, fraction=0.0):
        """First cell, or a given fraction of equal-volume cells, at Omega >= 1."""
        if not 0 <= fraction <= 1:
            raise ValueError("Invalid volume fraction")

        def crossed(energy):
            values = self.omega(energy)
            return np.count_nonzero(values >= 1) >= max(
                1, math.ceil(values.size * fraction)
            )

        low, hi = 0.0, 1.0
        while not crossed(hi):
            hi *= 2
            if hi > 1e4:
                raise ArithmeticError("No threshold")
        for _ in range(22):
            x = (low + hi) / 2.0
            if not crossed(x):
                low = x
            else:
                hi = x
        return hi
