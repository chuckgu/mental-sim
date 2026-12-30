"""Steady two-terminal Joule power on a saline and tissue voxel complex.

Each metal face has prescribed potential. All external faces are insulated.
The circuit geometry is reusable as fluid composition and local hydration vary.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg


@dataclass(frozen=True, slots=True)
class Solution:
    fractions: np.ndarray
    impedance_ohm: float
    current_error: float
    power_error: float
    node_error: float
    iterations: int

    @property
    def error(self):
        return max(self.current_error, self.power_error, self.node_error)

    def voltage(self, power_w):
        if not math.isfinite(power_w) or power_w < 0.0:
            raise ValueError("Invalid electrical power")
        return math.sqrt(power_w * self.impedance_ohm)

    def current(self, power_w):
        return self.voltage(power_w) / self.impedance_ohm

    def watts(self, power_w):
        self.voltage(power_w)
        return self.fractions * power_w


def _faces(poles):
    counts = np.zeros(poles.shape, dtype=np.int8)
    for axis in range(3):
        view = np.moveaxis(counts, axis, 0)
        mark = np.moveaxis(poles, axis, 0)
        view[1:] += mark[:-1]
        view[:-1] += mark[1:]
    return counts


class Conductor:
    """Finite-volume graph on only those components which join both terminals.

    Medium cells next to several metal faces can connect directly to both
    terminals. Dry voxels retain positive conductivity, hence the topology
    need only be built again on physical contact or material-mask changes.
    """

    def __init__(self, material, poles, pitch_mm):
        media, p = np.asarray(material), np.asarray(poles)
        if (
            not (math.isfinite(pitch_mm) and pitch_mm > 0)
            or media.dtype != bool
            or media.ndim != 3
            or p.shape != media.shape
            or p.dtype.kind != "i"
            or np.any((p < -1) | (p > 1))
            or np.any((p != 0) & media)
        ):
            raise ValueError("Invalid conductive volume, electrode or spacing")
        self.h = pitch_mm * 1e-3
        self.medium = media.copy()
        ends = [_faces(p == sign) for sign in (1, -1)]
        components, count = label(media)
        paths = np.ones(count + 1, dtype=bool)
        paths[0] = False
        for m in ends:
            paths &= np.bincount(components[m > 0], minlength=count + 1) > 0
        use = paths[components]
        if not use.any():
            raise ValueError("Open electrical circuit")
        self.active = use
        self.plus, self.minus = (t[use] for t in ends)
        self.length = n = int(use.sum())
        ids = np.full(media.shape, -1, dtype=np.int32)
        ids[use] = np.arange(n)
        # Assemble the positive directed edges first, then their transposes.
        # The sorted CSR sparsity pattern does not depend on conductivity.
        edges = []
        for axis in range(3):
            z = np.moveaxis(ids, axis, 0)
            a, b = z[:-1], z[1:]
            keep = (a >= 0) & (b >= 0)
            edges.append((a[keep], b[keep]))
        self.i, self.j = (np.concatenate(t) for t in zip(*edges, strict=True))
        idx = np.arange(n, dtype=np.int32)
        row = np.concatenate([self.i, self.j, idx])
        col = np.concatenate([self.j, self.i, idx])
        self.order = np.argsort(row, kind="stable")
        self.indices = col[self.order].copy()
        self.indptr = np.r_[
            0, np.cumsum(np.bincount(row, minlength=n), dtype=np.int32)
        ].astype(np.int32)
        self.previous = None

    def solve(self, conductivity):
        sigma = np.asarray(conductivity)
        if (
            sigma.shape != self.medium.shape
            or sigma.dtype.kind not in "fiu"
            or not np.all(np.isfinite(sigma))
            or (sigma < 0).any()
            or not np.array_equal(self.medium, sigma > 0)
        ):
            raise ValueError("Conductivity incompatible with electrode geometry")
        h = self.h
        half = 2.0 * h * sigma[self.active].astype(float, copy=False)
        a, b = half * self.plus, half * self.minus
        n = self.length
        i, j = self.i, self.j
        r = 1.0 / half
        g = 1.0 / (r[i] + r[j])
        diagonal = a + b + np.bincount(i, g, n) + np.bincount(j, g, n)
        if not np.all(np.isfinite(diagonal) & (diagonal > 0.0)):
            raise ValueError("Degenerate conductor")
        data = np.concatenate([-g, -g, diagonal])[self.order]
        operator = csr_matrix((data, self.indices, self.indptr), shape=(n, n))
        inv = diags(1 / diagonal)
        iterations = 0

        def count(_):
            nonlocal iterations
            iterations += 1

        v = self.previous
        for tolerance in (1e-11, 1e-13, 1e-15):
            v, info = cg(
                operator,
                a,
                M=inv,
                x0=v,
                rtol=tolerance,
                atol=0,
                maxiter=4000,
                callback=count,
            )
            if info or not np.all(np.isfinite(v)):
                raise ArithmeticError("Unconverged volume conductor")
            current = float(a @ (1 - v))
            if current <= 0 or not math.isfinite(current):
                raise ArithmeticError("Nonpositive terminal conductance")
            net = float(b @ v)
            residual = float(np.abs(operator @ v - a).sum())
            # Divide interior losses in proportion to the resistance of
            # each half. All contact dissipation belongs to the medium.
            squared = np.square(g * (v[i] - v[j]))
            heat = a * (1 - v) ** 2 + b * v**2
            heat += (np.bincount(i, squared, n) + np.bincount(j, squared, n)) * r
            total = float(heat.sum())
            err = (
                abs(net - current) / current,
                abs(total - current) / current,
                residual / current,
            )
            if max(err) <= 1e-7:
                break
        if not max(err) <= 1e-7 or not np.all((v >= -1e-6) & (v <= 1 + 1e-6)):
            raise ArithmeticError(f"Current or energy balance failed at {err}")
        self.previous = v
        z = np.zeros(self.medium.shape)
        z[self.active] = heat / total
        z.flags.writeable = False
        return Solution(z, 1 / current, *err, iterations)
