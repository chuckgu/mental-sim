"""Fast contact path for CPU practice only. No changes to ranked physics.

The balance kernel uses the MuJoCo headers and library in the installed wheel.
It makes no changes to the bone or joint state. A failed or unsupported solve
returns to Drive._solve, including its retries and time step subdivision.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import platform
import subprocess
import tempfile

import mujoco
import numpy as np

from . import fluted, servo
from .cut import Layer
from .material import REFERENCE_CORTEX

_D = ct.c_double
_V = _D * 3
_P = ct.c_void_p
_CAPACITY = 1024


class _Stock(ct.Structure):
    _fields_ = (
        [
            (k, _P)
            for k in "model state trial xyz wear price compacted phi solid soft plate".split()
        ]
        + [(k, ct.c_int) for k in "nx ny nz tool".split()]
        + [
            (k, _D)
            for k in (
                "tcp h radius edges min_edges u_ref exponent ratio min_bite max_bite spacing stiffness yield_mm"
            ).split()
        ]
        + [("base", _V), ("offset", _V)]
    )


class _Result(ct.Structure):
    _fields_ = [
        ("dx", _V),
        ("force", _V),
        ("support", _V),
        ("error", _D),
        ("torque", _D),
        ("tangential", _D),
        ("bite", _D),
        ("blocked", _D),
        ("count", ct.c_int),
        ("check_plate", ct.c_int),
        ("crush", ct.c_int),
    ]


# 6 step settings, 6 vectors, two 3x3 matrices, a 3x6 Jacobian, a 6x6
# inverse mass matrix and two joint vectors. See Step in dry_native.cpp.
_WIDTH = 6 + 6 * 3 + 9 * 2 + 18 + 36 + 6 * 2


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_suffix(".cpp")
    package = Path(mujoco.__file__).resolve().parent
    so = package / f"libmujoco.so.{mujoco.__version__}"
    if not so.is_file():
        raise RuntimeError("CPU practice needs the Studio Linux MuJoCo wheel")
    fingerprint = hashlib.sha256(
        source.read_bytes() + str(so).encode() + platform.machine().encode()
    )
    cache = source.parents[2] / ".build" / "dry"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"contact-{fingerprint.hexdigest()[:24]}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            temp = Path(directory) / "dry.so"
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-ffp-contract=off",
                    "-fno-math-errno",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-I",
                    str(package / "include"),
                    str(source),
                    str(so),
                    f"-Wl,-rpath,{package}",
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            temp.replace(path)
    lib = ct.CDLL(str(path))
    lib.dry_size.restype = ct.c_size_t
    if [lib.dry_size(i) for i in range(3)] != [
        ct.sizeof(_Stock),
        _WIDTH * 8,
        ct.sizeof(_Result),
    ]:
        raise RuntimeError("Incompatible dry solver layouts")
    solve = lib.dry_solve
    solve.argtypes = [ct.POINTER(_Stock), _P, ct.POINTER(_Result), _P, _P]
    solve.restype = ct.c_int
    return solve


@dataclass(frozen=True, slots=True)
class _Cut:
    """Mechanical data only. This event cannot be used for a fluid or heat ledger."""

    time_s: float
    dt_s: float
    rpm: float
    force_n: tuple
    torque_nm: float
    drive_j: float
    feed_j: float
    removed_mm3: float


class _Solver:
    """One instance per arm. All native pointers stay within the owned arrays."""

    drag = 0.0
    crush = np.empty(0)

    def __init__(self, drive):
        self.drive = drive
        self.reference = drive._solve
        self.solve = library()
        g = drive.grid
        m = g.mill
        robot = drive.robot.robot
        arm = robot.arm
        if (
            m.law != fluted.SPACED
            or m.aspect != 1
            or g.law.rub_mpa
            or g.mineral is None
            or (arm.m.nq, arm.m.nv, arm.m.nu) != (6, 6, 6)
        ):
            raise ValueError("Expected the dry version-4 robot and fluted ball")
        h = g.h
        first = g.base
        screen = (first > 0) & ((np.arange(g.shape[2]) - first) * h <= m.radius)
        # Only the material prices, not the current compaction ratios, are fixed.
        self.arrays = (
            g.xyz,
            g.wear,
            g.mineral * (m.resistance / REFERENCE_CORTEX),
            g.compacted,
            np.ascontiguousarray(g.fractions[g.layers]),
            g.solid,
            np.ascontiguousarray(g.layers == Layer.TRABECULAR),
            np.ascontiguousarray(screen),
        )
        for i, a in enumerate(self.arrays):
            if (
                a.dtype != np.dtype("f8" if i < 5 else "?")
                or not a.flags.c_contiguous
                or a.shape != (g.shape + (3,) if i == 0 else g.shape)
            ):
                raise ValueError("Unsupported stock array")
        stiffness = drive.support.hard_n_mm * h * h / (math.pi * m.radius * 0.1)
        self.stock = _Stock(
            arm.m._address,
            arm.data._address,
            robot.trial._address,
            *(a.ctypes.data for a in self.arrays),
            *g.shape,
            arm.tool,
            arm.tcp,
            h,
            m.radius,
            m.edges,
            min(m.edges, fluted.TIP_EDGES),
            g.law.u_ref,
            g.law.size_exp,
            g.law.normal_ratio,
            fluted.BOUND_UM,
            fluted.MAX_BITE_UM,
            m.population.law.spacing_mm,
            stiffness,
            drive.support.yield_mpa * h * h / stiffness,
            _V(*arm.base),
            _V(*robot.offset),
        )
        self.step = np.empty(_WIDTH)
        self.out = _Result()
        self.indices = np.empty(_CAPACITY, np.int32)
        self.fractions = np.empty(_CAPACITY)
        self.args = (
            ct.byref(self.stock),
            self.step.ctypes.data,
            ct.byref(self.out),
            self.indices.ctypes.data,
            self.fractions.ctypes.data,
        )
        self.dx = np.ctypeslib.as_array(self.out.dx)
        self._support = np.ctypeslib.as_array(self.out.support)
        self.blocked = np.ctypeslib.as_array(
            (_D * 1).from_buffer(self.out, _Result.blocked.offset)
        )
        self.edge_um = np.ctypeslib.as_array(
            (_D * 1).from_buffer(self.out, _Result.bite.offset)
        )
        self.slow = 0

    def __call__(self, dt, free, keff, external, working_rpm):
        d = self.drive
        frame = d.robot
        r = frame.robot
        out = self.out
        pad = max(0.1, math.hypot(*free) * 1.5)
        limit = d.grid.mill.torque_limit(working_rpm)
        self.step[:6] = (dt, working_rpm, limit, frame.db_free, frame.compliance, pad)
        np.concatenate(
            (
                d.tip,
                d.axis,
                d.velocity * dt,
                free,
                r.k @ r.command,
                r.prev,
                r.dv.ravel(),
                r.scale.ravel(),
                r.J.ravel(),
                r.inv.ravel(),
                r.bias,
                r.null,
            ),
            out=self.step[6:],
        )
        # During a jam the loaded bone can spring back by more than half a
        # voxel in one step. Separate roots then satisfy the same residual.
        # Use the reference branch selection before committing any change.
        if not self.solve(*self.args) or math.hypot(*self.dx) > d.grid.h / 2:
            self.slow += 1
            try:
                return self.reference(dt, free, keff, external, working_rpm)
            except ZeroDivisionError as error:
                # A motor just over its limit, and no cell that needs the whole
                # reach: the reference has nobody left to take torque from.
                # Nothing has moved yet, and half the step asks for twice as much.
                raise servo.BalanceFailure("No share of the torque") from error
        dx = self.dx.copy()
        if out.check_plate or out.crush:
            # Plate detachment can feed back into the cut. Retain the entire
            # work/fragment test on any step that could detach a plate.
            patch = servo.Patch(d.grid, d.tip, d.axis, d.support, dt, working_rpm, pad)
            return patch, dx, patch.resolve(dx, full=True), out.error
        # Drive only asks for a positive cut, maximum bite and maximum gap.
        # Each accepted sample keeps its own support force.
        self.support = self._support.copy()
        self.take = self.fractions[: min(1, out.count)]
        return self, dx, self if out.count or out.blocked else None, out.error

    def commit(self, dx, contact):
        """Keep the mechanics, skip the production of unused fluid particles."""
        d = self.drive
        g = d.grid
        out = self.out
        dt, rpm, limit = self.step[:3]
        g.demand_nm = out.torque
        g.utilization = out.torque / limit
        g.demand_w = math.tau * rpm / 60 * out.torque
        volume = 0.0
        if out.count:
            take = self.fractions[: out.count]
            g._apply(np.unravel_index(self.indices[: out.count], g.shape), take)
            volume = float(take.sum()) * g.h**3
        force = tuple(out.force)
        event = _Cut(
            g.elapsed + dt,
            dt,
            rpm,
            force,
            out.torque,
            math.tau * out.torque * rpm * dt / 60,
            -math.sumprod(force, dx / dt) * dt * 1e-3,
            volume,
        )
        g.elapsed += dt
        g.index += 1
        g.last = event
        g.total_mm3 += volume
        return event


# Only the rows read by the 500 Hz wrist, the contact test and the
# practice summary. The fluid tape and its particle packets are never sent.
_SAMPLES = np.dtype(
    [
        ("time_s", "f8"),
        ("tip_mm", "f8", 3),
        ("force_n", "f8", 3),
        ("rpm", "f8"),
        ("power_w", "f8"),
        ("load_n", "f8"),
        ("removed_mm3", "f8"),
        ("balance_n", "f8"),
    ]
)


class _Log:
    """Append amortized O(1) instead of copying the full tape every 0.1 s."""

    def __init__(self, trial):
        self.trial = trial
        self.data = np.empty(2048, _SAMPLES)
        self.n = 0

    def add(self, tick, phase, turn):
        s = tick.sample
        cut = s.cut
        if self.n == len(self.data):
            buf = np.empty(2 * self.n, _SAMPLES)
            buf[: self.n] = self.data
            self.data = buf
        self.data[self.n] = (
            cut.time_s,
            s.tip_mm,
            s.force_n,
            cut.rpm,
            cut.drive_j / cut.dt_s,
            s.load_n,
            cut.removed_mm3,
            s.balance_n,
        )
        self.n += 1

    def flush(self):
        self.trial.samples = self.data[: self.n]


def accelerate(machine):
    """Install on this dry machine only, never on the class or a scored run."""
    drive = machine.world.drive
    drive._solve = _Solver(drive)
    machine.log = _Log(machine.tape.trial)
    machine._append = machine.log.flush
    machine._append()
