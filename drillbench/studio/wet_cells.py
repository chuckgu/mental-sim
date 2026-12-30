"""Exact liquid volumes and shared face areas above a moving triangular graph."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    src = Path(__file__).with_suffix(".cpp")
    cache = src.parents[2] / ".build" / "surface"
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / ("cells-" + sha256(src.read_bytes()).hexdigest()[:24] + ".so")
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            tmp = Path(d) / "cells.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(lib)
    kernel = ct.CDLL(str(lib)).wet_cells

    def array(n):
        return np.ctypeslib.ndpointer(
            dtype=np.float64, ndim=n, flags=("C_CONTIGUOUS", "ALIGNED")
        )

    kernel.argtypes = [ct.c_int] * 4 + [array(n) for n in (1, 1, 1, 3, 4, 3)]
    kernel.restype = ct.c_int
    return kernel


def faces_in(box, patch):
    """Fluid box faces without ghosts, including partial outer columns."""
    axes = []
    for k, (lower, n) in enumerate(zip(box.lower, box.shape, strict=True)):
        points = np.linspace(lower, -lower, n - 1)
        if k < 2:
            a, b = patch.left[k], patch.right[k]
            if a < lower or b > -lower:
                raise ValueError("Pressure patch leaves water box")
            points = np.r_[
                a, points[(points > a + 1.0e-12) & (points < b - 1.0e-12)], b
            ]
        axes.append(points)
    return tuple(axes)


@dataclass(frozen=True, slots=True)
class Liquid:
    faces_mm: tuple
    volume_mm3: np.ndarray
    area_mm2: tuple
    mismatch_mm2: float

    def closure_mm2(self):
        """Sum of outward vectors of the open Cartesian faces."""
        return np.array(
            [
                f.take(-1, axis=k).sum() - f.take(0, axis=k).sum()
                for k, f in enumerate(self.area_mm2)
            ]
        )


def _bound(x, cap):
    # Roundoff at the limits only. Never repair an unresolved intersection.
    if not np.isfinite(x).all() or (x < -1.0e-11).any() or (x > cap + 1.0e-11).any():
        raise ArithmeticError("Unphysical open region in cut volume")
    np.clip(x, 0.0, cap, out=x)


def evaluate(patch, points, faces_mm):
    axes = tuple(np.require(a, np.float64, requirements=["C", "A"]) for a in faces_mm)
    if len(axes) != 3 or any(
        a.ndim != 1
        or len(a) < 2
        or not np.isfinite(a).all()
        or (np.diff(a) <= 1.0e-12).any()
        for a in axes
    ):
        raise ValueError("Expected three increasing physical face lists")
    if any(
        a[0] != patch.left[k] or a[-1] != patch.right[k] for k, a in enumerate(axes[:2])
    ):
        raise ValueError("Lateral grid must span exactly the active projected square")
    patch.integrate(points)
    tri = np.require(
        np.asarray(points, float)[patch.f], np.float64, requirements=["C", "A"]
    )
    nx, ny, nz = (len(a) - 1 for a in axes)
    if max(nx, ny, nz, len(tri)) >= 2**31 - 1:
        raise ValueError("Grid or surface outside native index range")
    layers = np.zeros((5, nx, ny, nz))
    top = np.zeros((nx, ny, nz + 1))
    failure = _kernel()(nx, ny, nz, len(tri), *axes, tri, layers, top)
    if failure:
        raise ArithmeticError(f"Invalid clipped pressure geometry ({failure})")
    vol, left, right, front, back = layers
    mismatch = float(
        max(
            np.max(abs(right[:-1] - left[1:]), initial=0.0),
            np.max(abs(back[:, :-1] - front[:, 1:]), initial=0.0),
        )
    )
    if mismatch > 1.0e-10:
        raise ArithmeticError(f"Incompatible shared face ({mismatch:.4g} mm^2)")
    x = np.concatenate((left, right[-1:]))
    y = np.concatenate((front, back[:, -1:]), axis=1)
    dx, dy, dz = np.ix_(*(np.diff(a) for a in axes))
    _bound(vol, dx * dy * dz)
    _bound(x, dy * dz)
    _bound(y, dx * dz)
    _bound(top, dx * dy)
    return Liquid(axes, vol.copy(), (x, y, top), mismatch)
