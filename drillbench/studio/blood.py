"""Bounded finite-volume whole-blood transport on the pressure carrier.

The scalar is a volume fraction in the liquid, with no settling. Compute
a single signed flux per face and use it in BOTH adjacent cells. Account for
the measured residual of the MAC projection by transporting total liquid
volume too. Never clip away red-cell mass or re-normalize the field.
"""

from dataclasses import dataclass
import math
from weakref import WeakMethod
import numpy as np

from ..engine import wp
from .current import FREE

# Boundary sums use two 30-bit limbs. No ordering dependence from the GPU's
# floating-point atomic scheduler, including on the recirculation path.
BASE = 1 << 30


@wp.func
def _add(a: wp.array(dtype=wp.int64), p: int, amount: wp.float64):
    v = amount * wp.float64(BASE)
    hi = wp.int64(v)
    lo = wp.int64((v - wp.float64(hi)) * wp.float64(BASE))
    wp.atomic_add(a, 2 * p, hi)
    wp.atomic_add(a, 2 * p + 1, lo)


@wp.func
def _faces(face: wp.array3d(dtype=wp.vec3), i: int, j: int, k: int):
    """Total outflow and net outflow of one cell."""
    right = face[i, j, k]
    out = wp.float64(0.0)
    net = wp.float64(0.0)
    for d in range(3):
        q = wp.vec3i(i, j, k)
        q[d] -= 1
        left = face[q[0], q[1], q[2]][d]
        out += wp.float64(wp.max(right[d], 0.0)) + wp.float64(wp.max(-left, 0.0))
        net += wp.float64(right[d]) - wp.float64(left)
    return wp.vec2d(out, net)


@wp.kernel
def _limits(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    interval: wp.float64,
    v: wp.array3d(dtype=wp.float64),
    bounds: wp.array(dtype=float),
):
    # Changes nothing, so it can run before the projection is accepted.
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        return
    one = wp.float64(1.0)
    before = v[i, j, k]
    if before == wp.float64(0.0):
        before = one
    f = _faces(face, i, j, k)
    low = wp.min(before, before - f[1] * interval)
    if low <= wp.float64(0.0):
        wp.atomic_max(bounds, 2, 1.0)
        return
    # Most cells are far from the maximum. Look first, then compete for it.
    a = float(f[0] * interval / low)
    b = float(wp.abs(before - f[1] * interval - one))
    if not (a <= bounds[0]):
        wp.atomic_max(bounds, 0, a)
    if not (b <= bounds[1]):
        wp.atomic_max(bounds, 1, b)


@wp.kernel
def _prepare(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    buffer: wp.float64,
    c: wp.array3d(dtype=wp.float64),
    v: wp.array3d(dtype=wp.float64),
    div: wp.array3d(dtype=wp.float64),
    ledger: wp.array(dtype=wp.int64),
):
    i, j, k = wp.tid()
    before = v[i, j, k]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if kind[i, j, k] != FREE:
        if before > zero:
            _add(ledger, 7, before * c[i, j, k])
            _add(ledger, 9, before)
            c[i, j, k] = zero
            v[i, j, k] = zero
        return
    if before == zero:
        # A newly wetted cell exchanges with the compliant compartment.
        _add(ledger, 8, buffer)
        _add(ledger, 10, one)
        c[i, j, k] = buffer
        v[i, j, k] = one
    div[i, j, k] = _faces(face, i, j, k)[1]


@wp.func
def _minmod(x: wp.float64, y: wp.float64):
    zero = wp.float64(0.0)
    return wp.max(zero, wp.min(x, y)) + wp.min(zero, wp.max(x, y))


@wp.func
def _donor(
    kind: wp.array3d(dtype=int),
    c: wp.array3d(dtype=wp.float64),
    i: int,
    j: int,
    k: int,
    d: int,
    u: wp.float64,
    code: int,
    buffer: wp.float64,
):
    q = wp.vec3i(i, j, k)
    sign = int(1)
    if u < wp.float64(0.0):
        q[d] += 1
        sign = -1
    if code != 0:
        if sign * code > 0:
            return c[q[0], q[1], q[2]]
        if wp.abs(code) >= 5:
            return wp.float64(1.0)
        if wp.abs(code) == 4:
            return buffer
        return wp.float64(0.0)
    val = c[q[0], q[1], q[2]]
    prev = wp.vec3i(q)
    prev[d] -= sign
    if kind[prev[0], prev[1], prev[2]] != FREE:
        return val
    nxt = wp.vec3i(q)
    nxt[d] += sign
    # Reconstruct only between liquid neighbours. With outgoing CFL <= 1/2
    # the minmod slope cannot export all of either constituent in one step.
    slope = _minmod(val - c[prev[0], prev[1], prev[2]], c[nxt[0], nxt[1], nxt[2]] - val)
    return val + wp.float64(0.5) * (wp.float64(1.0) - wp.abs(u)) * slope


@wp.kernel
def _flux(
    kind: wp.array3d(dtype=int),
    ports: wp.array3d(dtype=wp.vec3i),
    face: wp.array3d(dtype=wp.vec3),
    c: wp.array3d(dtype=wp.float64),
    params: wp.array(dtype=wp.float64),
    ledger: wp.array(dtype=wp.int64),
    flux: wp.array3d(dtype=wp.vec3d),
):
    i, j, k = wp.tid()
    f = wp.vec3d(wp.float64(0.0))
    speed = face[i, j, k]
    key = ports[i, j, k]
    for d in range(3):
        if speed[d] != 0.0:
            u = wp.float64(speed[d]) * params[0]
            code = key[d]
            b = u * _donor(kind, c, i, j, k, d, u, code, params[1])
            f[d] = b
            if code > 0:
                _add(ledger, code, b)
            elif code < 0:
                _add(ledger, -code, -b)
    flux[i, j, k] = f


@wp.kernel
def _move(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    c: wp.array3d(dtype=wp.float64),
    v: wp.array3d(dtype=wp.float64),
    div: wp.array3d(dtype=wp.float64),
    flux: wp.array3d(dtype=wp.vec3d),
    params: wp.array(dtype=wp.float64),
    bounds: wp.array(dtype=float),
):
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        return
    out = flux[i, j, k]
    delta = (
        (out[0] - flux[i - 1, j, k][0])
        + (out[1] - flux[i, j - 1, k][1])
        + (out[2] - flux[i, j, k - 1][2])
    )
    old = v[i, j, k]
    after = old - params[0] * div[i, j, k]
    fraction = c[i, j, k]
    value = (fraction * old - delta) / after
    if fraction > wp.float64(0.5):
        # Near saturation transport the smaller complement. Form the clear
        # flux per face, before summation, to preserve a pure donor exactly.
        clear = wp.float64(0.0)
        for d in range(3):
            q = wp.vec3i(i, j, k)
            q[d] -= 1
            right = wp.float64(face[i, j, k][d]) * params[0] - out[d]
            left = (
                wp.float64(face[q[0], q[1], q[2]][d]) * params[0]
                - flux[q[0], q[1], q[2]][d]
            )
            clear += right - left
        value = wp.float64(1.0) - ((wp.float64(1.0) - fraction) * old - clear) / after
    if not (value >= wp.float64(0.0) and value <= wp.float64(1.0)):
        wp.atomic_max(bounds, 2, 1.0)
    c[i, j, k] = value
    v[i, j, k] = after


@dataclass(frozen=True, slots=True)
class BloodBudget:
    """All entries ending in ml measure whole-blood volume."""

    initial_ml: float
    wall_ml: float
    vein_ml: float
    liquid_ml: float
    storage_ml: float
    portal_ml: float
    aspirated_ml: float
    reverse_ml: float
    displaced_ml: float
    returned_ml: float
    min_c: float
    max_c: float
    max_cell_volume_drift: float
    maximum_cfl: float
    substeps: int
    volume_error: float

    @property
    def released_ml(self):
        return self.wall_ml + self.vein_ml

    @property
    def relative(self):
        supply = self.initial_ml + self.released_ml
        current = (
            self.liquid_ml
            + self.storage_ml
            + self.portal_ml
            + self.aspirated_ml
            + self.reverse_ml
        )
        return abs(supply - current) / max(1.0e-15, supply)


class Blood:
    """Carrier volume includes liquid stored outside the fixed box.

    The buffer at zero gauge occupies a volume equal to the solid displacement
    in this synthetic box. At pressure P the coupled total is box + C P.
    Covered cells transfer their contents to the buffer, newly clear cells
    draw from its well-mixed contents. Wall exchange uses that same mixture.
    """

    def __init__(self, water):
        self.water = water
        self.cell = water.box.pitch**3 / 1000
        self.base_ml = math.prod(n - 2 for n in water.box.shape) * self.cell
        self.capacity = 0.0
        self.stored = 0.0
        self.initial = 0.0
        self.amounts = np.zeros(11)
        self.peak_substeps = 0
        self.substeps = 0
        self.drift = 0.0
        self.maximum_cfl = 0.0
        self.active = False
        self.known = None  # projection for which the step limits were computed
        self.pending = None  # storage exchange of the interval not yet booked
        self.graphs = {}
        d = water.device
        sh = water.box.shape
        self.concentration = wp.zeros(sh, dtype=wp.float64, device=d)
        self.volume = wp.zeros_like(self.concentration)
        self.div = wp.empty_like(self.volume)
        self.flux = wp.empty(sh, dtype=wp.vec3d, device=d)
        self.params = wp.empty(2, dtype=wp.float64, device=d)
        self.ledger = water.slate.array(22, wp.int64)
        self.bounds = water.slate.array(3, float)
        self.limits = water.slate.array(3, float)
        water.follow = WeakMethod(self._limit)

    @property
    def target_ml(self):
        return self.base_ml + self.water.circuit.compliance * self.water.pressure

    def seed(self, field, *, prior_exchange=0.0):
        """Optional analytical initial condition. The fixture starts clear."""
        f = self.water
        free = f.kind.numpy() == FREE
        a = np.ascontiguousarray(field, dtype=np.float64)
        if (
            self.active
            or f.pose is None
            or a.shape != free.shape
            or not np.isfinite(a).all()
            or np.any((a < 0.0) | (a > 1.0))
            or np.any(a[~free] != 0.0)
        ):
            raise ValueError("Invalid initial blood field")
        self.concentration.assign(a)
        self.initial = float(a.sum()) * self.cell
        self.volume.assign(free.astype(float))
        self.capacity = self.target_ml - int(free.sum()) * self.cell - prior_exchange
        self.active = True

    def _one(self):
        f = self.water
        f._launch(
            _flux,
            f.kind,
            f.ports,
            f.face,
            self.concentration,
            self.params,
            self.ledger,
            self.flux,
        )
        f._launch(
            _move,
            f.kind,
            f.face,
            self.concentration,
            self.volume,
            self.div,
            self.flux,
            self.params,
            self.bounds,
        )

    def _run(self, n):
        if not self.water.device.is_cuda:
            for _ in range(n):
                self._one()
            return
        # Reuse a short, bounded set of graph sizes even during a startup impulse.
        batch = min(16, n)
        while n:
            batch = min(batch, n)
            if batch not in self.graphs:
                with wp.ScopedCapture(device=self.water.device) as cap:
                    for _ in range(batch):
                        self._one()
                self.graphs[batch] = cap.graph
            wp.capture_launch(self.graphs[batch])
            n -= batch

    def _limit(self):
        f = self.water
        if self.active:
            self.limits.zero_()
            interval = wp.float64(f.last_dt / f.box.pitch)
            f._launch(_limits, f.kind, f.face, interval, self.volume, self.limits)
            self.known = f.steps

    def _collect(self, values):
        """Book the last interval. Its ledger came with a later read."""
        if self.pending is None:
            return
        exchange, self.pending = self.pending, None
        limbs = values(self.ledger).reshape(-1, 2)
        if values(self.bounds)[2]:
            raise FloatingPointError("Blood escaped admissible interval")
        change = (limbs[:, 0].astype(float) + limbs[:, 1] / BASE) * (self.cell / BASE)
        # Integrate each external flux once. Storage and changes in occupied
        # cells are internal transfers, not losses at the portal.
        self.amounts += change
        self.stored += change[4] + change[7] - change[8]
        self.capacity += exchange + change[9] - change[10]
        if not 0.0 <= self.stored <= self.capacity:
            raise FloatingPointError("Invalid blood reservoir after transport")

    def advance(self, dt):
        """Move blood through the accepted faces.

        The step limits and the ledger of the previous interval are read
        together with the projection. The new ledger stays on the device
        until the next one, or until a report asks for it.
        """
        f = self.water
        if dt != f.last_dt or dt <= 0.0:
            raise ValueError("Blood and pressure intervals must coincide")
        exchange = f.outward[3] * dt / 60.0
        if not self.active:
            if f.outward[4] == 0.0 and f.outward[5] == 0.0:
                return
            self.seed(np.zeros(f.box.shape), prior_exchange=exchange)
        values = f.values
        if self.known != f.steps:
            self._limit()
            values = f.slate.read()
        self.known = None
        self._collect(values)
        if not 0.0 <= self.stored <= self.capacity or self.capacity <= 0.0:
            raise RuntimeError("Invalid compliant volume")
        peak, drift, failure = map(float, values(self.limits))
        if failure or not math.isfinite(peak) or peak > 512:
            raise FloatingPointError("Unresolved transport capacity")
        buffer = self.stored / self.capacity
        interval = dt / f.box.pitch
        self.ledger.zero_()
        self.bounds.zero_()
        f._launch(
            _prepare,
            f.kind,
            f.face,
            wp.float64(buffer),
            self.concentration,
            self.volume,
            self.div,
            self.ledger,
        )
        n = max(1, math.ceil(2 * peak))
        self.peak_substeps = max(self.peak_substeps, n)
        self.substeps += n
        self.drift = max(self.drift, drift)
        self.maximum_cfl = max(self.maximum_cfl, peak / n)
        self.params.assign(np.array([interval / n, buffer], dtype=float))
        self._run(n)
        self.pending = exchange

    def report(self):
        if self.pending is not None:
            self._collect(self.water.slate.read())
        c = self.concentration.numpy()
        a = self.amounts
        v = self.volume.numpy()
        present = float(np.sum(v * c)) * self.cell
        volume_error = (
            abs(float(v.sum()) * self.cell + self.capacity - self.target_ml)
            / self.target_ml
            if self.active
            else 0.0
        )
        r = BloodBudget(
            self.initial,
            -a[5],
            -a[6],
            present,
            self.stored,
            a[2],
            a[3],
            a[1],
            a[7],
            a[8],
            float(c.min()),
            float(c.max()),
            self.drift,
            self.maximum_cfl,
            self.substeps,
            volume_error,
        )
        if not (
            r.relative <= 1e-6 and volume_error <= 1e-6 and 0 <= r.min_c <= r.max_c <= 1
        ):
            raise RuntimeError(f"Unbalanced liquid or blood ledger {r}")
        return r
