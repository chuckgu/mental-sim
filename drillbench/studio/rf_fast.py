"""A local CPU stencil for repeated electrical solves in an RF window."""

import ctypes as ct
from functools import lru_cache
import hashlib
import math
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
        ct.c_double,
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
        self._warm = np.zeros(self.medium.shape, float)
        self.active = base.active.copy()
        self.complement = False
        self.retried = False
        self.reference = self.raw_error = 0.0

    def set_power_reference(self, watts, peak_v):
        """Conductance at voltage saturation in units of the native stencil."""
        if not (0 < watts < math.inf and 0 < peak_v < math.inf):
            raise ValueError("Invalid active generator parameters")
        limit_ohm = peak_v**2 / (2 * watts)
        self.reference = 1 / (self.h * limit_ohm)

    @property
    def previous(self):
        """Last accepted potential in the original terminal convention."""
        if self.complement:
            return np.where(self.active, 1.0 - self._warm, 0.0)
        return self._warm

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
        x = self._warm.copy()
        a = np.zeros_like(x)
        totals = np.zeros(4)
        reverse = self.complement
        high, low = (self.minus, self.plus) if reverse else (self.plus, self.minus)
        solve = library()
        it = solve(*s.shape, s, high, low, x, a, totals, self.reference)
        # A standalone conductivity comparison has no generator scale.
        # Powered trials always use the requested-power criterion directly.
        retry = it == -4 and not self.reference
        if retry:
            # A dry terminal can leave tiny differences between voltages
            # near one. Solve for 1-V from zero, swapping the two Dirichlet
            # values. Edge currents change sign but their squares do not.
            # Use the entire original acceptance test again, exactly once.
            reverse = not reverse
            x.fill(0.0)
            a.fill(0.0)
            totals.fill(0.0)
            it = solve(*s.shape, s, low, high, x, a, totals, self.reference)
        if it < 0 or not np.isfinite(totals).all() or totals[0] <= 0 or totals[2] <= 0:
            raise ArithmeticError(f"Native voltage solve failed at status {it}")
        left, right, heat, imbalance = map(float, totals)
        if reverse:
            left, right = right, left
        if min(left, right) <= 0:
            raise ArithmeticError("Missing terminal current")
        scale = max(left, self.reference)
        defects = (abs(left - right), abs(left - heat), imbalance)
        errors = tuple(v / scale for v in defects)
        self.raw_error = max(defects) / left
        if max(errors) > 1e-7:
            raise ArithmeticError(f"Unbalanced finite-volume solution {errors}")
        self._warm = x
        self.complement = reverse
        self.retried = retry
        a /= heat
        a.flags.writeable = False
        return Solution(a, 1 / (self.h * left), *errors, it)


class NativeDrive(Drive):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.electrical = Native(self.electrical)
