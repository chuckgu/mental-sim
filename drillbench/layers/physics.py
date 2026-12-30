"""Independent mechanical, thermal and flow states for each robot experiment."""

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess

import numpy as np

from . import WORK


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("step.cpp")
    WORK.mkdir(parents=True, exist_ok=True)
    lib = WORK / ("layers-" + sha256(source.read_bytes()).hexdigest()[:16] + ".so")
    if not lib.exists():
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        os.replace(tmp, lib)
    return ct.CDLL(str(lib))


@lru_cache(maxsize=3)
def kernel(*, studio=False, oriented=False):
    dll = library()
    advance = dll.advance_rig if oriented else dll.advance_l4 if studio else dll.advance
    advance.argtypes = [ct.c_int] * 2 + [ct.c_double] * 4 + [ct.c_void_p] * 11
    if studio or oriented:
        advance.argtypes += [ct.c_double]
    if oriented:
        advance.argtypes += [ct.c_void_p, ct.c_double, ct.c_double]
    advance.restype = ct.c_int
    return advance


class Circuit:
    def __init__(self, p):
        self.patch = p
        self.gap = np.zeros(len(p.pipes), bool)
        self.seal = np.zeros(len(p.ports))
        self.out = np.zeros_like(self.seal)
        self.mass = self.drained = self.issued = self.rate = self.balance = 0.0
        self.solve()

    def solve(self):
        p = self.patch
        a, b = p.pipes.T
        vent = np.zeros(len(p.ports))
        for end in a, b:
            np.add.at(vent, end[self.gap], 0.62)
        vent *= 1 - self.seal
        g = 5.0 * (~self.gap)
        A = np.diag(vent)
        for i, j in [(a, b), (b, a)]:
            np.add.at(A, (i, i), g)
            np.add.at(A, (i, j), -g)
        A[0, 0] += 2.25
        A[p.outlets, p.outlets] += 0.32
        source = np.zeros(len(vent))
        source[0] = 2.25
        self.pressure = np.linalg.solve(A, source)
        self.out = vent * self.pressure
        self.rate = float(self.out.sum())
        err = (
            2.25 * (1 - self.pressure[0])
            - 0.32 * self.pressure[p.outlets].sum()
            - self.rate
        )
        self.balance = max(self.balance, abs(err))

    def step(self, w, dt, rinse):
        p = self.patch
        prev = self.gap.copy()
        self.gap |= w.active[p.pipe_index] == 0
        sealed = np.clip(w.dose[p.ports] / 0.48, 0, 1)
        if not np.array_equal(prev, self.gap) or not np.array_equal(self.seal, sealed):
            self.seal = sealed
            self.solve()
        added = self.rate * dt
        self.issued += added
        self.mass += added
        removed = self.mass * (-np.expm1(-dt * (0.42 + rinse * 4.2)))
        self.mass -= removed
        self.drained += removed


class Tissue:
    def __init__(self, patch):
        self.p = p = patch
        self.q = p.rest.copy()
        self.active = np.ones(len(p.edges), np.uint8)
        self.memory = np.zeros(len(p.edges))
        self.temp = np.zeros(len(p.rest))
        self.dose = np.zeros(len(p.rest))
        self.circuit = Circuit(p)
        self.integrate = kernel()
        self.fields = (
            p.rest,
            self.q,
            p.props,
            p.edges,
            p.spring,
            self.active,
            self.memory,
            self.temp,
            self.dose,
        )
        if not all(a.flags.c_contiguous for a in self.fields):
            raise ValueError("Noncontiguous input")
        self.pointers = [v.ctypes.data for v in self.fields]
        self.last = np.zeros(9)
        self.heat_balance = self.net_heat = 0.0
        self.previous = None
        self.cut_at = None
        self.elapsed = 0.0
        self.max_root = self.max_load = 0.0

    def cut(self, tip, previous):
        # Intersect the swept blade edge with the deformed stitch line.
        p = self.p
        a, b = p.seam_pairs.T
        A, B = self.q[a], self.q[b]
        plane = tip[1]
        denom = B[:, 1] - A[:, 1]
        t = (plane - A[:, 1]) / np.where(np.abs(denom) > 1e-9, denom, 1.0)
        hit = A + t[:, None] * (B - A)
        near = (hit[:, 0] >= min(previous[0], tip[0]) - 0.15) & (
            hit[:, 0] <= max(previous[0], tip[0]) + 0.15
        )
        cross = (
            (t >= 0)
            & (t <= 1)
            & (np.abs(denom) > 1e-9)
            & (np.abs(hit[:, 2] - tip[2]) < 0.53)
        )
        mask = near & cross
        if mask.any():
            self.active[p.seams[mask]] = 0
            if self.cut_at is None:
                self.cut_at = self.elapsed

    def step(self, tip, mode="probe", dt=0.004):
        if (
            mode not in ("blade", "probe", "heat", "rinse", "sham")
            or not 0 < dt <= 0.005
        ):
            raise ValueError("Material step")
        tip = np.ascontiguousarray(tip, dtype=float)
        if tip.shape != (3,) or not np.isfinite(tip).all():
            raise ValueError("Tool location")
        if mode == "blade":
            self.cut(tip, tip if self.previous is None else self.previous)
        self.previous = tip.copy()
        self.last.fill(0)
        power = 5.2 if mode == "heat" else 0.0
        rinse = float(mode == "rinse")
        radius = 0.105 if mode in ("blade", "sham") else 0.88
        rc = self.integrate(
            len(self.q),
            len(self.active),
            dt,
            radius,
            power,
            rinse,
            *self.pointers,
            tip.ctypes.data,
            self.last.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError("Tissue outside numerical domain")
        self.circuit.step(self, dt, rinse)
        self.net_heat += self.last[8]
        self.heat_balance = max(self.heat_balance, abs(self.net_heat - self.temp.sum()))
        self.elapsed += dt
        self.max_load = max(self.max_load, self.last[3] + self.last[4])
        self.max_root = max(self.max_root, self.motion(1))
        return self.last[:3].copy()

    def motion(self, i):
        m = self.p.maps[i]
        return float(np.linalg.norm((self.q - self.p.rest)[m], axis=1).max())

    def opening(self):
        g = self.p.grid[1]
        return np.linalg.norm(self.q[g[:, 11]] - self.q[g[:, 10]], axis=1) - 0.42
