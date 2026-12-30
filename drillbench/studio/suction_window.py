"""A single pressure circuit and deforming fixture on a milled saline grid."""

from dataclasses import asdict

import numpy as np
from scipy.ndimage import label

from ..engine import wp
from .blood import Blood
from .current import Boundary, FREE, OUTER
from .hydraulics import Circuit, Supply
from .lip_ports import Bed, PLANE_MM, routing
from .pressure_flow import PressureFlow, carrier_interval
from .surface_aspiration import SurfaceChamber, Command

__all__ = ["LipFlow", "SuctionWindow", "Command"]
TASK = "l4-aspiration/3"
ENGINE = "atlas-l4-aspiration/3"


@wp.kernel
def _split(
    coordinates: wp.array(dtype=wp.vec3i),
    weights: wp.array(dtype=wp.vec3),
    ports: wp.array3d(dtype=wp.vec3i),
    rates: wp.array(dtype=float),
    target: wp.array3d(dtype=wp.vec3),
):
    # Each thread owns a cell, including corners with two port directions.
    n = wp.tid()
    p = coordinates[n]
    i, j, k = p[0], p[1], p[2]
    code = ports[i, j, k]
    v = target[i, j, k]
    w = weights[n]
    for d in range(3):
        if wp.abs(code[d]) == 3:
            v[d] = rates[3] * w[d]
    target[i, j, k] = v


def connected(stock, box, z):
    """Isolate liquid pockets closed by the grid, before applying any flow."""
    x, y, h = box.xyz
    free = ~(stock | ((x * x + y * y < OUTER**2) & (h >= z)))
    interior = np.s_[1:-1, 1:-1, 1:-1]
    water = free[interior]
    comp, n = label(water)
    if n == 0:
        raise ValueError("No water")
    if n == 1:
        return stock, 0
    volumes = np.bincount(comp.ravel())[1:]
    isolated = water & (comp != int(np.argmax(volumes) + 1))
    result = stock.copy()
    result[interior] |= isolated
    return result, int(isolated.sum())


class LipFlow(PressureFlow):
    """Signed, conservative wet faces. Port areas in cells need not equal bore area."""

    _previous_stock = None

    def connect(self, stock, mouth_z, gates):
        if (
            stock.shape != self.box.shape
            or stock.dtype != np.bool_
            or not -7 <= mouth_z <= 7
            or gates.ndim != 1
            or gates.size < 8
            or not np.all((gates >= 0.0) & (gates <= 1.0))
            or (
                self._previous_stock is not None
                and gates.size != self.map.fraction.shape[1]
            )
        ):
            raise ValueError("Invalid pore geometry")
        b = self.box
        k = np.searchsorted(b.xyz[2].ravel(), mouth_z)
        edge = float(b.lower[2] + (k - 1) * b.pitch)
        pose = Boundary(tip=(0.0, 0.0, 18.0), mouth=(0.0, 0.0, edge), irrigation=0.0)
        if self.pose != pose or not np.array_equal(self._previous_stock, stock):
            resolved, self.pockets = connected(stock, b, edge)
            super().geometry(resolved, pose)
            self._previous_stock = stock.copy()
            self.map = routing(self.kind.numpy(), b, edge, len(gates))
            self.direct_faces = int(self.areas[3])
            self._install()
        self.height_error_mm = abs(edge - mouth_z)
        self.open_fraction = float(gates.mean())
        if self.open_fraction < 1.0e-12:
            self.open_fraction = 0.0
        a = self.map
        w = a.weights(gates)
        self.side = float(w[a.index[:, 3] != 2].sum())
        # The standard pressure drive computes the rate per face. Redistribute
        # that exact total at the wet footprint without changing the circuit.
        self._coefficients[self._entries] = w * a.sign * len(w)
        self._weights.assign(self._coefficients)

    def _install(self):
        a = self.map
        codes = self.ports.numpy().copy()
        codes[abs(codes) == 3] = 0
        if np.any(codes[tuple(a.index.T)] != 0):
            raise ValueError("Suction overlaps another port")
        codes[tuple(a.index.T)] = a.sign * 3
        self.ports.assign(codes)
        self.areas = self.areas.copy()
        self.areas[3] = len(a.index)
        self.tally.assign(self.areas.astype(np.int32))
        coords, inv = np.unique(a.index[:, :3], axis=0, return_inverse=True)
        self._coords = wp.array(
            coords.astype(np.int32), dtype=wp.vec3i, device=self.device
        )
        self._entries = (inv.ravel(), a.index[:, 3])
        self._coefficients = np.zeros((len(coords), 3), np.float32)
        self._weights = wp.empty(len(coords), dtype=wp.vec3, device=self.device)

    def _transport(self, travel, cold):
        # The pressure driver has finished imposing its default rates at this
        # point. The transported field and predictor must see the same faces.
        self._launch(
            _split,
            self._coords,
            self._weights,
            self.ports,
            self.rates,
            self.target,
            shape=len(self._coefficients),
        )
        super()._transport(travel, cold)


class _Restrained(SurfaceChamber):
    """External clamp supports all suction force at the resting positions."""

    peak_support_mn = 0.0

    def _advance(self, flow, weights, end, dt):
        self.peak_support_mn = max(self.peak_support_mn, flow.seal_mn)
        return self.motion.surface.gap(self.motion.y, end), 0.0


class SuctionWindow:
    """Short, local suction commands on an uncut specimen with pre-existing blood."""

    def __init__(
        self,
        access,
        tissue,
        *,
        initial_mm=0.45,
        height_cm=50.0,
        quadrature=1,
        device=None,
        restrained=False,
    ):
        model = _Restrained if restrained else SurfaceChamber
        self.chamber = c = model(
            tissue,
            initial_mm=initial_mm,
            height_cm=height_cm,
            circuit=Circuit(),
            quadrature=quadrature,
        )
        self.water = LipFlow(
            access.box, circuit=c.circuit, feed=Supply(height_cm), device=device
        )
        self.bed = Bed(access, c.motion.surface)
        self._prepare()
        self.blood = Blood(self.water)
        self.time_s = 0.0
        self.flux = np.zeros(6)
        self.side_ml = self.directly_closed_ml = self.max_flow_error = 0.0
        self.start = c.pressure
        self.max_offset_mm = self.max_height_error_mm = 0.0
        self.max_pockets = 0

    def _prepare(self):
        c = self.chamber
        s = c.motion.surface
        y = c.motion.y
        gates = s.sectors(y, c.offset_mm)
        self.water.connect(self.bed.mask(y), PLANE_MM + c.offset_mm, gates)

    def seed(self, amount_ml):
        """Uniform synthetic dilution within a short annulus around the tip."""
        f = self.water
        if self.time_s or not 0.0 < amount_ml < 1.0:
            raise ValueError("Only seed before the first step")
        x, y, z = f.box.xyz
        r2 = x * x + y * y
        select = (
            (r2 > OUTER**2) & (r2 < 1.5**2) & (z >= PLANE_MM) & (z < PLANE_MM + 1.0)
        )
        select &= f.kind.numpy() == FREE
        cells = int(select.sum())
        size = cells * self.blood.cell
        if amount_ml > size:
            raise ValueError("Insufficient liquid for this tracer")
        self.blood.seed(select * (amount_ml / size))
        return cells

    def step(self, command, dt=0.00025):
        c = self.chamber
        f = self.water
        if not 0.0 < dt <= carrier_interval(f.box):
            raise ValueError("Unresolved time interval")
        if f.air:
            raise ValueError("Stopped after air ingress")
        if self.time_s:
            self._prepare()
        r = c.step(command, dt)
        if abs(r.flow.open_fraction - f.open_fraction) > 1.0e-10:
            raise RuntimeError("Inconsistent mechanical and hydraulic apertures")
        delta = r.flow.dt_s
        if delta:
            f.advance(r.flow)
        f.pressure = c.pressure
        f.air = c.air
        if delta:
            self.blood.advance(delta)
            self.flux += f.outward * (delta / 60.0)
            self.side_ml += f.outward[2] * (delta / 60.0) * f.side
            if not f.direct_faces:
                self.directly_closed_ml += f.outward[2] * (delta / 60.0)
            self.max_flow_error = max(self.max_flow_error, f.flux_error)
            self.max_offset_mm = max(self.max_offset_mm, f.map.max_offset_mm)
            self.max_height_error_mm = max(self.max_height_error_mm, f.height_error_mm)
            self.max_pockets = max(self.max_pockets, f.pockets)
        self.time_s = r.time_s
        return r

    def report(self):
        f = self.water
        a = self.blood.report()
        c = self.chamber
        scale = max(1e-15, float(abs(self.flux).max()))
        storage = c.circuit.compliance * (c.pressure - self.start)
        mass = max(abs(self.flux.sum()), abs(storage - self.flux[3])) / scale
        meter = f.check()
        water = max(self.max_flow_error, mass, meter.relative)
        if max(a.volume_error, a.relative, water) > 1e-6 or meter.wall_leak:
            raise RuntimeError("Unbalanced flux or leakage")
        return dict(
            time_s=self.time_s,
            events=c.events,
            contact_s=c.contact_s,
            peak_support_mn=getattr(c, "peak_support_mn", 0.0),
            pressure_steps=f.steps,
            reset_steps=f.skipped,
            pressure_mmhg=f.pressure,
            aspirated_ml=float(self.flux[2]),
            side_ml=float(self.side_ml),
            no_bottom_ml=float(self.directly_closed_ml),
            wall_leak=meter.wall_leak,
            last_divergence_s_inv=meter.peak_divergence,
            water_error=water,
            volume_error=a.volume_error,
            blood_error=a.relative,
            blood=asdict(a),
            max_route_mm=self.max_offset_mm,
            max_height_error_mm=self.max_height_error_mm,
            isolated_cells=self.max_pockets,
        )
