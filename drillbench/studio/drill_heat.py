"""CPU finite-volume heat balance on a one-way replay of actual milling work.

Temperatures refer to the synthetic bone. No neural injury label is inferred.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .thermometry import PROPERTIES, Tissue
from .rf_media import LATENT_J_MG
from .cut import Layer

WATER_C = PROPERTIES[Tissue.WATER].capacity_j_mm3_k * 1000.0  # J/(mL K)
PORE_J = PROPERTIES[Tissue.WATER].density * 1e-3 * LATENT_J_MG  # J/mm³
METERS = (
    "input_j",
    "chips_j",
    "vapor_j",
    "tool_j",
    "to_air_j",
    "to_water_j",
    "effluent_j",
    "bulk_c",
    "contact_max_c",
)


@dataclass(frozen=True)
class Bath:
    """Zero volume means a prescribed ambient gas temperature."""

    surface_w_m2k: float
    volume_ml: float
    flow_ml_min: float
    inlet_c: float = 25.0
    after_w_m2k: float | None = None

    def __post_init__(self):
        if not (
            0 <= self.surface_w_m2k < math.inf
            and 0 <= self.volume_ml < math.inf
            and 0 <= self.flow_ml_min < math.inf
            and (self.volume_ml or not self.flow_ml_min)
            and 0 <= self.inlet_c < 100
            and (self.after_w_m2k is None or 0 <= self.after_w_m2k < math.inf)
        ):
            raise ValueError("Invalid fluid boundary")


AIR = Bath(10.0, 0.0, 0.0)


@dataclass(frozen=True)
class Spec:
    """Fractions of total work to bone and of the remainder to liquid."""

    bath: Bath
    bone: float = 0.15
    other_to_water: float = 1.0
    free_water: float = 0.05
    initial_c: float = 37.0
    heat_scale: float = 1.0

    def __post_init__(self):
        if not (
            all(
                0 <= x <= 1
                for x in (
                    self.bone,
                    self.other_to_water,
                    self.free_water,
                    self.heat_scale,
                )
            )
            and 0 <= self.initial_c < 100
            and (self.bath.volume_ml or not self.other_to_water)
        ):
            raise ValueError("Invalid heat partition")


def box_gain(watts, volume_ml, flow_ml_min, duration_s):
    """Rise above inlet temperature, isolated mixed tank at constant power."""
    if not (volume_ml > 0 and flow_ml_min >= 0 and duration_s >= 0):
        raise ValueError("Check volume, flow and duration")
    a = duration_s * flow_ml_min / (60 * volume_ml)
    return (
        watts * duration_s / (volume_ml * WATER_C) * (-math.expm1(-a) / a if a else 1.0)
    )


@lru_cache(maxsize=1)
def _solver():
    src = Path(__file__).with_suffix(".cpp")
    cache = src.parents[2] / ".build" / "drill-heat"
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / ("plate-" + hashlib.sha256(src.read_bytes()).hexdigest()[:24] + ".so")
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            temp = Path(d) / "plate.so"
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
                    str(temp),
                ],
                check=True,
            )
            temp.replace(lib)
    fn = ct.CDLL(str(lib)).drill_heat

    def buf(dtype=np.float64, dim=1, mutable=False):
        flags = ("C_CONTIGUOUS", "ALIGNED")
        return np.ctypeslib.ndpointer(
            dtype=dtype, ndim=dim, flags=flags + (("WRITEABLE",) if mutable else ())
        )

    fn.argtypes = (
        [ct.c_int] * 5
        + [buf(), buf(dim=3), buf(dim=3)]
        + [buf(dim=3, mutable=True)] * 3
        + [
            buf(mutable=True),
            buf(),
            buf(np.int64),
            buf(np.int32),
            buf(),
            buf(),
            buf(dim=2, mutable=True),
        ]
    )
    fn.restype = ct.c_int
    return fn


class Domain:
    def __init__(self, pitch, capacity, conductivity, spec):
        # Volumetric sensible capacity and conductivity in J/mm³/K and W/mm/K.
        self.capacity = np.ascontiguousarray(capacity, dtype=np.float64) * pitch**3
        self.k = np.ascontiguousarray(conductivity, dtype=np.float64)
        shape = self.capacity.shape
        if not (
            0 < pitch < math.inf
            and self.k.shape == shape
            and len(shape) == 3
            and min(shape) > 0
            and self.k.size < 2**30
            and np.all((self.k > 0) & np.isfinite(self.k))
            and np.all((self.capacity > 0) & np.isfinite(self.capacity))
        ):
            raise ValueError("Incomplete thermal material grid")
        self.spec = spec
        self.pitch = pitch
        self.t = np.full(shape, spec.initial_c, dtype=np.float64)
        self.left = np.ones(shape)
        self.latent = np.full(
            shape, PORE_J * pitch**3 * spec.free_water, dtype=np.float64
        )
        self.meter = np.zeros(len(METERS))
        self.meter[-2:] = (spec.bath.inlet_c, spec.initial_c)
        self.parity = 0

    @classmethod
    def uniform(cls, shape, pitch, *, capacity, conductivity, spec):
        return cls(pitch, np.full(shape, capacity), np.full(shape, conductivity), spec)

    @classmethod
    def from_layers(cls, layers, pitch, spec):
        x = np.asarray(layers)
        if x.dtype.kind not in "ui" or not np.all((x >= 0) & (x <= 2)):
            raise ValueError("Unknown layer")

        def fill(a, b):
            data = np.empty(3)
            data[Layer.CORTEX] = a
            data[Layer.TRABECULAR] = b
            data[Layer.TRANSITION] = 0.5 * (a + b)
            return data[x]

        a, b = PROPERTIES[Tissue.CORTICAL], PROPERTIES[Tissue.CANCELLOUS]
        return cls(
            pitch,
            fill(a.capacity_j_mm3_k, b.capacity_j_mm3_k),
            fill(a.conductivity, b.conductivity) * 1e-3,
            spec,
        )

    def copy(self):
        import copy

        other = copy.copy(self)
        for key in ("t", "left", "latent", "meter"):
            setattr(other, key, getattr(self, key).copy())
        return other

    def ledger(self):
        """All solid energies are signed relative to uncut bone at initial_c."""
        q = dict(zip(METERS, map(float, self.meter), strict=True))
        s = self.spec
        q["stored_j"] = float(
            np.sum(self.capacity * self.left * (self.t - s.initial_c))
        )
        q["water_j"] = float(
            WATER_C * s.bath.volume_ml * (q["bulk_c"] - s.bath.inlet_c)
        )
        q["to_bone_j"] = q["input_j"] * s.bone
        q["to_burr_j"] = q["input_j"] * (1 - s.bone)
        q["burr_to_water_j"] = q["to_burr_j"] * s.other_to_water
        q["wall_j"] = q["to_water_j"] - q["burr_to_water_j"] + q["to_air_j"]
        q["bone_error_j"] = q["to_bone_j"] - math.fsum(
            q[k] for k in ("chips_j", "stored_j", "vapor_j", "wall_j")
        )
        q["water_error_j"] = q["to_water_j"] - q["water_j"] - q["effluent_j"]
        q["error_j"] = q["input_j"] - math.fsum(
            q[k]
            for k in (
                "tool_j",
                "chips_j",
                "vapor_j",
                "stored_j",
                "to_air_j",
                "water_j",
                "effluent_j",
            )
        )
        return q

    def advance(self, tape, start, stop, part=1.0):
        """Run [start,stop) with a fractional last interval for a depth branch."""
        if not (
            0 <= start < stop <= len(tape.dt)
            and tape.layers.shape == self.t.shape
            and tape.offsets.shape == (len(tape.dt) + 1,)
        ):
            raise ValueError("Invalid interval")
        offsets = tape.offsets[start : stop + 1]
        if not 0 <= offsets[0] <= offsets[-1] <= len(tape.cells):
            raise ValueError("Invalid interval offsets")
        sl = slice(offsets[0], offsets[-1])
        return self._apply(
            tape.dt[start:stop],
            offsets - offsets[0],
            tape.cells[sl],
            tape.left[sl],
            tape.heat[sl],
            part,
        )

    def cool(self, duration_s, step_s):
        if not 0 < step_s <= duration_s < math.inf:
            raise ValueError("Invalid cooling interval")
        n = math.ceil(duration_s / step_s - 1e-12)
        dt = np.full(n, duration_s / n)
        return dt, self._apply(
            dt,
            np.zeros(n + 1, np.int64),
            np.empty(0, np.int32),
            np.empty(0),
            np.empty(0),
            1.0,
            stopped=True,
        )

    def _apply(self, dt, offsets, ix, left, heat, part, *, stopped=False):
        if not (
            0 < part <= 1
            and len(dt) < 2**30
            and offsets[0] == 0
            and offsets[-1] == len(ix)
            and np.all((offsets >= 0) & (offsets <= len(ix)))
            and np.all(np.diff(offsets) >= 0)
            and np.all((ix >= 0) & (ix < self.t.size))
            and np.all((dt > 0) & np.isfinite(dt))
            and ix.shape == left.shape == heat.shape
            and np.all(np.isfinite(heat) & (heat >= 0))
            and np.all((left >= 0) & (left <= 1))
            and all(
                a.shape == self.capacity.shape
                for a in (self.k, self.t, self.left, self.latent)
            )
            and self.meter.shape == (len(METERS),)
        ):
            raise ValueError("Invalid heat increment")
        s = self.spec
        b = s.bath
        p = np.array(
            [
                self.pitch,
                s.initial_c,
                b.inlet_c,
                (
                    b.after_w_m2k
                    if stopped and b.after_w_m2k is not None
                    else b.surface_w_m2k
                )
                * 1.0e-6,
                b.volume_ml * WATER_C,
                b.flow_ml_min / (60 * b.volume_ml) if b.volume_ml else 0.0,
                s.bone,
                s.other_to_water,
                s.heat_scale,
                part,
            ],
            dtype=np.float64,
        )
        samples = np.empty((len(dt), 4))
        rc = _solver()(
            *self.t.shape,
            len(dt),
            self.parity,
            p,
            self.capacity,
            self.k,
            self.t,
            self.left,
            self.latent,
            self.meter,
            dt,
            offsets,
            ix,
            left,
            heat,
            samples,
        )
        if rc or not np.isfinite(self.t).all() or not np.isfinite(samples).all():
            raise ValueError(
                "Reversed removal, missing surface or invalid thermal state"
            )
        self.parity = (self.parity + len(dt)) % 2
        return samples


class Metrics:
    """Follow the hottest lower surface cell, counting strict crossings."""

    def __init__(self, initial_c, inlet_c):
        self.time = 0.0
        self.canal = self.prev = self.skin = initial_c
        self.bulk = inlet_c
        self.peak_s = 0.0
        self.location = 0
        self.above = {43: 0.0, 47: 0.0}

    def extend(self, dt, samples):
        y = samples[:, 0]
        x = np.r_[self.prev, y[:-1]]
        for threshold in self.above:
            # Linearly interpolated fraction of each interval strictly above threshold.
            cross = (x > threshold) != (y > threshold)
            frac = ((x > threshold) & (y > threshold)).astype(float)
            frac[cross] = (np.maximum(x[cross], y[cross]) - threshold) / np.abs(
                y[cross] - x[cross]
            )
            self.above[threshold] += float(np.sum(dt * frac))
        peak = int(y.argmax())
        if y[peak] > self.canal:
            self.canal = float(y[peak])
            self.peak_s = self.time + float(dt[: peak + 1].sum())
            self.location = int(samples[peak, 3])
        self.time += float(dt.sum())
        self.prev = float(y[-1])
        self.skin = max(self.skin, float(samples[:, 1].max()))
        self.bulk = max(self.bulk, float(samples[:, 2].max()))

    def read(self):
        return dict(
            canal_c=self.canal,
            peak_s=self.peak_s,
            peak_column=self.location,
            surface_c=self.skin,
            fluid_c=self.bulk,
            last_c=self.prev,
            above_43_s=self.above[43],
            above_47_s=self.above[47],
            open_43=self.prev > 43,
            open_47=self.prev > 47,
        )


def branch(tape, domain, *, post_s=20.0, cool_step_s=0.01):
    """Branch before the first step crossing each thickness. No later cut is used."""
    import copy

    tape.verify()
    s = domain.spec
    track = Metrics(s.initial_c, s.bath.inlet_c)
    done = 0
    original = domain.copy()
    out = []
    for event in tape.stops:
        i = event.index
        if event.jump or not done <= i < len(tape.dt):
            raise ValueError("Cannot interpolate a discontinuous or out-of-order stop")
        if i > done:
            track.extend(tape.dt[done:i], original.advance(tape, done, i))
            done = i
        d = original.copy()
        m = copy.deepcopy(track)
        m.extend(
            tape.dt[i : i + 1] * event.fraction,
            d.advance(tape, i, i + 1, event.fraction),
        )
        depth = float(d.left.sum(axis=2).min()) * d.pitch
        stop = d.ledger()
        if not (
            math.isclose(depth, event.target_mm, abs_tol=1e-9)
            and math.isclose(
                stop["input_j"], event.heat_j * s.heat_scale, abs_tol=1e-10
            )
            and math.isclose(event.time_s, m.time, abs_tol=1e-10)
        ):
            raise ArithmeticError("Thermal branch lost the mechanical clock")
        cut = m.read()
        dt, curve = d.cool(post_s, cool_step_s)
        m.extend(dt, curve)
        end = d.ledger()
        for q in (stop, end):
            if max(
                abs(q["error_j"]), abs(q["water_error_j"]), abs(q["bone_error_j"])
            ) > 1.0e-6 * max(1.0e-6, q["input_j"]):
                raise ArithmeticError("Unaccounted heat")
        out.append(
            dict(
                at_s=event.time_s,
                depth_mm=depth,
                target_mm=event.target_mm,
                cutting=cut,
                stop=stop,
                end=end,
                **m.read(),
            )
        )
    return out
