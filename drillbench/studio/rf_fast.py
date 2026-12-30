"""A local CPU stencil for repeated electrical solves in an RF window."""

import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .rf_drive import Drive
from .rf_field import Solution


@lru_cache(maxsize=1)
def library():
    src = Path(__file__).with_name("rf_stencil.cpp")
    cache = src.parents[2] / ".build" / "electrical"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / ("rf-" + hashlib.sha256(src.read_bytes()).hexdigest()[:24] + ".so")
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            tmp = Path(folder) / "solve.so"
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
            tmp.replace(out)
    func = ct.CDLL(str(out)).solve_rf
    floats = np.ctypeslib.ndpointer(
        dtype=np.float64, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    ints = np.ctypeslib.ndpointer(
        dtype=np.int8, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED")
    )
    func.argtypes = [ct.c_int] * 3 + [
        floats,
        ints,
        ints,
        floats,
        floats,
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
    ]
    func.restype = ct.c_int
    return func


class Native:
    """Reuse the reference connectivity and electrode face counts."""

    def __init__(self, base):
        self.h = base.h
        self.medium = base.medium.copy()
        self.plus = np.zeros(self.medium.shape, np.int8)
        self.minus = np.zeros(self.medium.shape, np.int8)
        self.plus[base.active] = base.plus
        self.minus[base.active] = base.minus
        self.previous = np.zeros(self.medium.shape, float)
        self.active = base.active.copy()

    def solve(self, sigma):
        s = np.asarray(sigma)
        if (
            s.shape != self.medium.shape
            or s.dtype.kind not in "fiu"
            or not np.isfinite(s).all()
            or (s < 0).any()
            or not np.array_equal(self.medium, s > 0)
        ):
            raise ValueError("Invalid electrical material map")
        s = np.require(
            np.where(self.active, s, 0.0), dtype=np.float64, requirements=["C", "A"]
        )
        x = self.previous.copy()
        a = np.zeros_like(x)
        totals = np.zeros(4)
        it = library()(*s.shape, s, self.plus, self.minus, x, a, totals)
        if it < 0 or not np.isfinite(totals).all() or totals[0] <= 0 or totals[2] <= 0:
            raise ArithmeticError(f"Native voltage solve failed at status {it}")
        left, right, heat, imbalance = map(float, totals)
        errors = (abs(left - right) / left, abs(left - heat) / left, imbalance / left)
        if max(errors) > 1e-7:
            raise ArithmeticError(f"Unbalanced finite-volume solution {errors}")
        self.previous = x
        a /= heat
        a.flags.writeable = False
        return Solution(a, 1 / (self.h * left), *errors, it)


class NativeDrive(Drive):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.electrical = Native(self.electrical)
