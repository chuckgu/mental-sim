"""An independent, steady, resistive tissue calculation for thermal diagnostics.

Use one volt RMS between two terminals. Interior links contain a half volume
of each material in series. Terminal links contain only one half volume.
No values or state from this diagnostic enter the live benchmark.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg


@dataclass(frozen=True, slots=True)
class Distribution:
    voltage_v: np.ndarray
    heat_w: np.ndarray
    current_a: float
    current_error: float
    energy_error: float
    node_error: float


def _physical(x):
    a = np.asarray(x)
    if (
        a.ndim != 3
        or not np.issubdtype(a.dtype, np.number)
        or np.iscomplexobj(a)
        or not np.isfinite(a).all()
        or (a < 0).any()
    ):
        raise ValueError("Expected nonnegative 3-D real data")
    return np.asarray(a, dtype=float)


def _links(active, half):
    """Number each unique internal face only once."""
    ids = np.full(active.shape, -1)
    ids[active] = np.arange(len(half))
    left = []
    right = []
    for axis in range(3):
        stack = np.moveaxis(ids, axis, 0)
        a, b = stack[:-1], stack[1:]
        valid = (a >= 0) & (b >= 0)
        left.append(a[valid])
        right.append(b[valid])
    i, j = np.concatenate(left), np.concatenate(right)
    return i, j, 1.0 / (1.0 / half[i] + 1.0 / half[j])


def solve(sigma_s_m, pitch_mm, positive, negative):
    """Return the unit drive field with insulating sides and voids.

    Each terminal array gives the fraction of one exposed face in a
    connected cell. The caller specifies the positions of those faces.
    The two terminals may not touch the same cell at this resolution.
    """
    sigma, a, b = map(_physical, (sigma_s_m, positive, negative))
    if (
        not (math.isfinite(pitch_mm) and pitch_mm > 0)
        or a.shape != sigma.shape
        or b.shape != sigma.shape
        or np.any((a > 0) & (b > 0))
        or np.any((a + b > 1) | ((a + b > 0) & (sigma == 0)))
    ):
        raise ValueError("Invalid spacing or electrode coverage")

    # Open components have no current. Fix their gauge explicitly and
    # never let them make a floating block in the sparse system.
    group, count = label(sigma > 0)
    plus = np.bincount(group[a > 0], minlength=count + 1) > 0
    minus = np.bincount(group[b > 0], minlength=count + 1) > 0
    active = (plus & minus)[group]
    if not active.any():
        raise ValueError("Open circuit between the electrodes")
    half = 2 * pitch_mm * 1e-3 * sigma[active]
    upper = a[active] * half
    lower = b[active] * half
    i, j, g = _links(active, half)
    size = (len(half),) * 2
    conductance = coo_matrix((g, (i, j)), shape=size).tocsr()
    conductance = conductance + conductance.T
    total = upper + lower + np.asarray(conductance.sum(axis=1)).ravel()
    op = diags(total) - conductance
    if not np.isfinite(total).all() or np.min(total) <= 0:
        raise ValueError("Degenerate conductance")
    v, info = cg(op, upper, M=diags(1 / total), rtol=1.0e-12, atol=0.0, maxiter=4000)
    if info != 0 or not np.all((v >= -1e-9) & (v <= 1.0 + 1e-9)):
        raise RuntimeError("Invalid potential or unconverged resistive solve")
    current = float(upper @ (1.0 - v))
    if not math.isfinite(current) or current <= 0:
        raise RuntimeError("Lost electrical path")
    out = float(lower @ v)

    # Dissipate I² R in the correct material on each side. A symmetric
    # split of link power is wrong when the conductivities differ.
    squared = np.square(g * (v[i] - v[j]))
    heat = upper * (1 - v) ** 2 + lower * v**2
    heat += (
        np.bincount(i, squared, minlength=len(v))
        + np.bincount(j, squared, minlength=len(v))
    ) / half
    current_error = abs(current - out) / current
    energy_error = abs(current - float(heat.sum())) / current
    node_error = float(np.abs(op @ v - upper).sum()) / current
    if not max(current_error, energy_error, node_error) <= 1.0e-8:
        raise RuntimeError("Unclosed node, terminal or energy balance")

    voltage = (plus & ~minus)[group].astype(float)
    voltage[active] = v
    field = np.zeros_like(voltage)
    field[active] = heat
    return Distribution(
        voltage, field, current, current_error, energy_error, node_error
    )
