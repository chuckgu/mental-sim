"""Pressure driven liquid on the /6 staggered grid, using the same projection.

Four hydraulic boundaries connect to a compliant reservoir. Extra signed codes
5 and 6 are reserved for the exposed trabeculae and lumen. A positive code
points out of the liquid in the positive axis direction. Positive rates are
outward even at negatively oriented faces. Cells are never volume sources.
"""

from dataclasses import dataclass
import math
import numpy as np

from ..engine import wp
from .current import Chamber, FREE, BORE, _centres
from .mixture import Mixture
from .hydraulics import Circuit, Bleeding, Supply, Flow
from .saline import NU

ENGINE = "atlas-l4-perfusion/1"


def carrier_interval(box):
    """Keep the nominal inlet travel in cells fixed under mesh refinement."""
    return min(0.001, 0.003 * box.pitch)


def controlled(rate, dt):
    """Balanced, prescribed jet for analytic tests only."""
    return Flow(dt, 0.0, rate, rate, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)


def abrupt(old, new, dt):
    """At least a 1% jump per ms. A flow starting or ceasing also counts."""
    return old != new and abs(new - old) >= 0.01 * abs(old) * (dt / 0.001)


@wp.kernel
def _ports(
    kind: wp.array3d(dtype=int),
    section: wp.array3d(dtype=int),
    origin: wp.vec3,
    h: float,
    mouth: wp.vec3,
    code: wp.array3d(dtype=wp.vec3i),
    counts: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    if k == 1:
        # Nominal opening at this exact sub-cell position. Normalising
        # by the continuous disk would bias even an unobstructed tube.
        x = origin[0] + (float(i) - 0.5) * h - mouth[0]
        y = origin[1] + (float(j) - 0.5) * h - mouth[1]
        if x * x + y * y < BORE * BORE:
            wp.atomic_add(counts, 0, 1)
    c = wp.vec3i(0)
    p = section[i, j, k]
    if p > 0:
        if p == 1:
            c[0] = -1
        elif p == 2:
            c[0] = 2
        else:
            c[2] = 3
        wp.atomic_add(counts, p, 1)
    # Exchange with the compliant volume outside the rigid MAC box.
    # Spread over both transverse walls to avoid inventing a small jet.
    if j == 0 and kind[i, 1, k] == FREE:
        c[1] = -4
    elif j == kind.shape[1] - 2 and kind[i, j, k] == FREE:
        c[1] = 4
    if c[1] != 0:
        wp.atomic_add(counts, 4, 1)
    code[i, j, k] = c


@wp.kernel
def _impose(
    code: wp.array3d(dtype=wp.vec3i),
    drive: wp.array3d(dtype=wp.vec3),
    rates: wp.array(dtype=float),
    target: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    a = code[i, j, k]
    u = drive[i, j, k]
    for d in range(3):
        v = a[d]
        if v > 0:
            u[d] = rates[v]
        elif v < 0:
            u[d] = -rates[-v]
    target[i, j, k] = u


@wp.kernel
def _flux(
    code: wp.array3d(dtype=wp.vec3i),
    face: wp.array3d(dtype=wp.vec3),
    meter: wp.array(dtype=wp.float64),
):
    i, j, k = wp.tid()
    a = code[i, j, k]
    u = face[i, j, k]
    for d in range(3):
        p = a[d]
        if p > 0:
            wp.atomic_add(meter, p - 1, wp.float64(u[d]))
        elif p < 0:
            wp.atomic_add(meter, -p - 1, wp.float64(-u[d]))


@dataclass(frozen=True, slots=True)
class Meter:
    """Physical rates including storage and blood, measured on the MAC grid."""

    inlet: float
    portal: float
    suction: float
    storage: float
    wall: float
    vein: float
    peak_divergence: float
    wall_leak: float

    @property
    def relative(self):
        diff = (
            self.inlet
            + self.wall
            + self.vein
            - self.portal
            - self.suction
            - self.storage
        )
        return abs(diff) / max(
            1.0e-10,
            abs(self.inlet),
            self.portal,
            self.suction,
            abs(self.storage),
            self.wall,
            self.vein,
        )


class PressureFlow(Mixture):
    """One geometry refresh per mechanical update and one pressure solve per dt.

    The controller sets only feed height, valve and vacuum. The connected
    0-D circuit supplies a physical gauge pressure. The local MAC pressure
    remains a kinematic difference, not an absolute tissue measurement.
    """

    def __init__(self, box=Chamber(), *, device=None, circuit=Circuit(), feed=Supply()):
        super().__init__(box, device=device)
        if not math.isclose(circuit.tube.diameter_mm, 2 * BORE):
            raise ValueError("Mouth and line diameters disagree")
        self.circuit = circuit
        self.pressure = circuit.steady(feed).pressure_mmhg
        self.previous = None
        self.pose = None
        self.spun = False
        self.air = False
        self.steps = self.skipped = 0
        self.outward = np.zeros(6, float)
        self.flux_error = 0.0
        self.ports = wp.zeros(box.shape, dtype=wp.vec3i, device=self.device)
        self.tally = wp.zeros(7, dtype=int, device=self.device)
        self.rates = wp.zeros(7, dtype=float, device=self.device)
        self.port_meter = wp.zeros(6, dtype=wp.float64, device=self.device)
        self.drive_field = wp.zeros_like(self.face)
        self.request = np.zeros(6)
        self.areas = np.zeros(7, np.int64)
        self.open_fraction = 0.0
        self.water_mm3 = 0.0

    @property
    def skip_fraction(self):
        return self.skipped / max(1, self.steps)

    def update(self, *args, **kwargs):
        raise TypeError("Use geometry() and drive() for a pressure-driven boundary")

    def geometry(self, stock, pose, *, sources=None):
        """Stock maps include the fluid seal. Recount after any pose change."""
        if pose.suction or pose.irrigation:
            raise ValueError("The circuit owns the port rates")
        if stock is None and self.pose == pose and sources is None:
            return
        self.spun = self.pose is not None and self.pose.rpm != pose.rpm
        self.pose = pose
        self._boundary(stock, pose, self.drive_field)
        self.tally.zero_()
        mouth = wp.vec3(*(pose.mouth or (100.0,) * 3))
        self._launch(
            _ports,
            self.kind,
            self.section,
            self.origin,
            self.box.pitch,
            mouth,
            self.ports,
            self.tally,
        )
        if sources is not None:
            sources.tag(self)
        self.areas = self.tally.numpy().copy()
        n = self.areas[0]
        if self.areas[3] > n or min(self.areas[1:3]) == 0 or self.areas[4] == 0:
            raise ValueError("Inconsistent carrier port raster")
        self.open_fraction = float(self.areas[3] / n) if n else 0.0
        self.water_mm3 = int(self.counts.numpy()[3]) * self.box.pitch**3

    def drive(self, feed, source=Bleeding(), *, dt=None):
        limit = carrier_interval(self.box)
        if dt is None:
            dt = limit
        if dt > limit + 1e-12:
            raise ValueError("Reduce the carrier interval on this grid")
        if self.air:
            raise ValueError("Terminated on air ingress")
        result = self.circuit.step(
            self.pressure, dt, feed, source, open_fraction=self.open_fraction
        )
        if result.dt_s:
            self.advance(result)
        self.pressure = result.pressure_mmhg
        self.air = result.air
        return result

    def advance(self, flow):
        """Use the last accepted geometry, varying flux without rerasterizing."""
        dt = flow.dt_s
        h = self.box.pitch
        if self.pose is None or not 0.0 < dt <= 0.002 or NU * dt / h**2 > 0.12:
            raise ValueError("Missing geometry or invalid diffusion interval")
        requested = np.array(
            [
                -flow.inlet,
                flow.outlet,
                flow.suction,
                flow.storage,
                -flow.wall,
                -flow.vein,
            ],
            float,
        )
        scale = max(1.0, np.abs(requested).max())
        if (
            np.any((self.areas[1:] == 0) & (requested != 0.0))
            or not np.isfinite(requested).all()
            or abs(requested.sum()) > scale * 1.0e-7
        ):
            raise ValueError("Unbalanced flux or closed port")
        self.request[:] = requested
        per = np.zeros(7, "f")
        per[1:] = requested / (np.maximum(1, self.areas[1:]) * 0.06 * h * h)
        self.rates.assign(per)
        self._launch(_impose, self.ports, self.drive_field, self.rates, self.target)
        reset_next = (
            self.first
            or self.spun
            or any(abrupt(a, b, dt) for a, b in zip(self.previous[:3], requested[:3]))
        )
        self.theta = 0.0 if self.first or self.skip else self.damping
        self.skipped += int(self.theta == 0.0)
        self.steps += 1
        wp.copy(self.previous_phi, self.phi)
        self._transport(dt / h, self.first)
        self._predict(self.pose, dt)
        self._project_step()
        self.previous = requested
        self.spun = False
        self.skip = reset_next
        self.last_dt = dt
        self.bc = self.pose  # rates are in outward, not in /6 fields
        self.flux = self.outward[:3] * np.array([-1.0, 1.0, 1.0])

    def _project_step(self):
        """Same pressure equation and stopping test as the prescribed carrier.

        The /6 flux audit is specific to three ports without storage. Here
        there are six signed port classes including two distinct sources.
        """
        h = self.box.pitch
        self._right_hand_side()
        self._iterations(initial=True)
        self.iterations = 2
        self.restarted = False
        blocks = math.ceil(100 / h / self.block) if self.first else 1
        while True:
            self._solve(blocks)
            self.iterations += blocks * self.block
            self._project_faces()
            self.residual.zero_()
            self._launch(_centres, self.kind, self.face, h, self.counts, self.velocity)
            self.peak = float(self.counts.numpy()[4]) * 0.001
            if self.peak <= 1.0:
                break
            if self.iterations >= round(140 / h) and not self.restarted:
                self.phi.zero_()
                self._iterations(initial=True)
                self.restarted = True
                self.iterations += 2
                blocks = math.ceil(100 / h / self.block)
            elif self.iterations >= round(450 / h):
                raise FloatingPointError(
                    f"Unresolved pressure divergence {self.peak:g} /s"
                )
            else:
                blocks = math.ceil(10 / h / self.block)
        self.first = False
        self.port_meter.zero_()
        self._launch(_flux, self.ports, self.face, self.port_meter)
        self.outward[:] = self.port_meter.numpy() * (0.06 * h * h)
        scale = max(1.0e-10, float(np.max(abs(self.request))))
        self.flux_error = (
            max(
                float(abs(self.outward - self.request).max()),
                abs(float(self.outward.sum())),
            )
            / scale
        )
        if not np.isfinite(self.flux_error) or self.flux_error > 1.0e-6:
            raise RuntimeError("Measured MAC flows disagree with circuit")

    def check(self):
        """Independent CPU audit of every signed boundary face."""
        face = self.face.numpy().astype(float)
        if not np.isfinite(face).all():
            raise FloatingPointError("Non-finite current")
        kind, port = self.kind.numpy(), self.ports.numpy()
        leak = 0.0
        div = np.zeros(kind.shape)
        for d in range(3):
            wall = ((kind != FREE) | (np.roll(kind, -1, axis=d) != FREE)) & (
                port[..., d] == 0
            )
            leak = max(leak, float(abs(face[..., d][wall]).max(initial=0)))
            div += face[..., d] - np.roll(face[..., d], 1, axis=d)
        peak = float(np.abs(div[kind == FREE]).max() / self.box.pitch)
        flux = np.bincount(
            abs(port.ravel()), weights=(np.sign(port) * face).ravel(), minlength=7
        )
        q = flux[1:] * (0.06 * self.box.pitch**2) * [-1, 1, 1, 1, -1, -1]
        return Meter(*map(float, q), peak, leak)

    def leak(self):
        return self.check().wall_leak
