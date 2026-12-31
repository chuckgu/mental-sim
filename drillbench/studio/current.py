"""Conservative, quasi-steady submerged carrier flow in coupon-local millimetres.

One ghost layer. A vector at (i,j,k) stores normal speeds on the three
positive faces of that cell. Walls and exterior fluxes are fixed in the
projection. The scalar potential has an arbitrary gauge, not a measured pressure.
"""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np

from ..engine import wp
from .lamina import RADIUS, TOP
from .saline import NU, IRRIGATION, pump_ml_min

FREE, STOCK, BURR, TUBE, WALL = 0, 1, 2, 3, 4
POCKET = 5  # water isolated from inlet by the unresolved tool/stock gap
SHAFT = 1.08
BORE = 0.70
OUTER = 0.90


@dataclass(frozen=True)
class Chamber:
    pitch: float = 1 / 3

    def __post_init__(self):
        if not 0.1 <= self.pitch <= 2 / 3:
            raise ValueError("Invalid fluid grid")

    @cached_property
    def shape(self):
        m = round(49 / 3 / self.pitch)
        return (m + 2, m + 2, round(16 / self.pitch) + 2)

    @cached_property
    def lower(self):
        # Origin of the interior domain. Index 1 is the first fluid centre.
        return -(np.array(self.shape) - 2) * self.pitch * 0.5

    @cached_property
    def xyz(self):
        return np.ix_(
            *(
                o + (np.arange(n) - 0.5) * self.pitch
                for o, n in zip(self.lower, self.shape)
            )
        )

    def index_map(self, grid):
        """Nearest mechanical centre. The padding in the stock is zero."""
        return np.ix_(
            *(
                np.clip(
                    np.floor((x.ravel() + origin - ax[0]) / grid.h + 0.5).astype(int),
                    0,
                    len(ax) - 1,
                )
                for x, origin, ax in zip(self.xyz, TOP, grid.axes)
            )
        )


@dataclass(frozen=True, slots=True)
class Boundary:
    tip: tuple = (0.0, 0.0, 1.65)
    rpm: float = 0.0
    mouth: tuple | None = None
    suction: float = 0.0
    irrigation: float = IRRIGATION

    def __post_init__(self):
        if not (
            0 <= self.suction <= self.irrigation <= 500.0 and 0 <= self.rpm <= 80000.0
        ):
            raise ValueError("Impossible rate or speed")
        if len(self.tip) != 3 or not all(math.isfinite(v) for v in self.tip):
            raise ValueError("Invalid rotor location")
        if self.mouth is None:
            if self.suction:
                raise ValueError("Missing mouth")
        elif len(self.mouth) != 3 or not all(-7.0 <= v <= 7.0 for v in self.mouth):
            raise ValueError("Invalid mouth location")


@dataclass(frozen=True, slots=True)
class Flux:
    inlet: float
    portal: float
    suction: float
    peak_divergence: float
    wall_leak: float

    @property
    def relative(self):
        return abs(self.inlet - self.portal - self.suction) / max(1.0e-15, self.inlet)


@wp.kernel
def _walls(
    solid: wp.array3d(dtype=int),
    origin: wp.vec3,
    h: float,
    tip: wp.vec3,
    mouth: wp.vec3,
    kind: wp.array3d(dtype=int),
    counts: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    if (
        i == 0
        or j == 0
        or k == 0
        or i == solid.shape[0] - 1
        or j == solid.shape[1] - 1
        or k == solid.shape[2] - 1
    ):
        kind[i, j, k] = WALL
        return
    p = origin + (wp.vec3(float(i), float(j), float(k)) - wp.vec3(0.5)) * h
    r = p - tip
    a = p - mouth
    if solid[i, j, k] != 0:
        kind[i, j, k] = STOCK
    elif wp.dot(r, r) < RADIUS * RADIUS or (
        r[2] > 0.0 and r[0] * r[0] + r[1] * r[1] < SHAFT * SHAFT
    ):
        kind[i, j, k] = BURR
    elif a[2] >= 0.0 and a[0] * a[0] + a[1] * a[1] < OUTER * OUTER:
        kind[i, j, k] = TUBE
    else:
        kind[i, j, k] = FREE
        wp.atomic_add(counts, 3, 1)


@wp.func
def _disk(p: wp.vec3, h: float, omega: float, rate: float):
    # Flux streamfunction -Q G(r) H(z) / 2pi, sampled on MAC faces.
    # The rotor spins about -Z. Its spherical flutes and wake are unresolved.
    u = wp.vec3(0.0)
    if omega > 0.0:
        r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
        t = r / RADIUS
        a = p[2] / RADIUS
        if r > 1.0e-6 and t < 3.0 and a > -1.5 and a < 3.0:
            b = SHAFT / RADIUS
            dr = wp.where(t < 1.0, 1.0 / (1.0 - b), -0.5)
            dz = wp.where(a < 1.0, 0.4, -0.5)
            x = wp.clamp(
                wp.where(t < 1.0, (t - b) / (1.0 - b), (3.0 - t) * 0.5), 0.0, 1.0
            )
            y = wp.clamp(wp.where(a < 1.0, (a + 1.5) * 0.4, (3.0 - a) * 0.5), 0.0, 1.0)
            g = x * x * (3.0 - 2.0 * x)
            f = y * y * (3.0 - 2.0 * y)
            scale = rate / (6.28318530718 * r * RADIUS)
            radial = scale * g * 6.0 * y * (1.0 - y) * dz
            axial = -scale * f * 6.0 * x * (1.0 - x) * dr
            # Average a decaying tangential wall layer across a grid cell.
            # Its length is sqrt(nu/omega), no prescribed surface-speed cap.
            thickness = wp.sqrt(NU / omega)
            gap = wp.max(0.0, wp.length(p) - RADIUS - 0.5 * h)
            swirl = (
                omega
                * RADIUS
                * thickness
                / h
                * (1.0 - wp.exp(-h / thickness))
                * wp.exp(-gap / thickness)
            )
            u = wp.vec3(
                (p[0] * radial + p[1] * swirl) / r,
                (p[1] * radial - p[0] * swirl) / r,
                axial,
            )
    return u


@wp.kernel
def _faces(
    kind: wp.array3d(dtype=int),
    origin: wp.vec3,
    h: float,
    tip: wp.vec3,
    mouth: wp.vec3,
    omega: float,
    rate: float,
    counts: wp.array(dtype=int),
    section: wp.array3d(dtype=int),
    star: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    if i + 1 == kind.shape[0] or j + 1 == kind.shape[1] or k + 1 == kind.shape[2]:
        return
    p = origin + (wp.vec3(float(i), float(j), float(k)) - wp.vec3(0.5)) * h
    here = kind[i, j, k] == FREE
    a = p - mouth
    code = int(0)
    # A coded face is on x for the ports and z for the cannula.
    if (
        i == 0
        and kind[1, j, k] == FREE
        and wp.length(wp.vec2(p[1] + 1.5, p[2] - 3.4)) <= 1.3
    ):
        code = 1
    elif (
        here
        and i == kind.shape[0] - 2
        and wp.length(wp.vec2(p[1] - 1.5, p[2] - 4.0)) <= 2.1
    ):
        code = 2
    elif (
        here
        and kind[i, j, k + 1] == TUBE
        and a[2] < 0.0
        and a[0] * a[0] + a[1] * a[1] < BORE * BORE
    ):
        code = 3
    if code > 0:
        wp.atomic_add(counts, code - 1, 1)
    section[i, j, k] = code
    v = wp.vec3(0.0)
    q = p - tip
    if here and omega > 0.0 and wp.dot(q, q) < 58.0:
        if kind[i + 1, j, k] == FREE:
            v[0] = _disk(q + wp.vec3(0.5 * h, 0.0, 0.0), h, omega, rate)[0]
        if kind[i, j + 1, k] == FREE:
            v[1] = _disk(q + wp.vec3(0.0, 0.5 * h, 0.0), h, omega, rate)[1]
        if kind[i, j, k + 1] == FREE:
            v[2] = _disk(q + wp.vec3(0.0, 0.0, 0.5 * h), h, omega, rate)[2]
    star[i, j, k] = v


@wp.kernel
def _impose(
    section: wp.array3d(dtype=int),
    counts: wp.array(dtype=int),
    rate: wp.vec3,
    star: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    code = section[i, j, k]
    if code > 0:
        q = rate[code - 1] / float(counts[code - 1])
        if code == 3:
            star[i, j, k] = star[i, j, k] + wp.vec3(0.0, 0.0, q)
        else:
            star[i, j, k] = star[i, j, k] + wp.vec3(q, 0.0, 0.0)


@wp.func
def _net(face: wp.array3d(dtype=wp.vec3), i: int, j: int, k: int):
    v = face[i, j, k]
    return (
        (v[0] - face[i - 1, j, k][0])
        + (v[1] - face[i, j - 1, k][1])
        + (v[2] - face[i, j, k - 1][2])
    )


@wp.kernel
def _poisson(
    kind: wp.array3d(dtype=int),
    star: wp.array3d(dtype=wp.vec3),
    rhs: wp.array3d(dtype=wp.vec2),
    phi: wp.array3d(dtype=float),
):
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        rhs[i, j, k] = wp.vec2(0.0)
        phi[i, j, k] = 0.0
        return
    n = (
        int(kind[i + 1, j, k] == FREE)
        + int(kind[i - 1, j, k] == FREE)
        + int(kind[i, j + 1, k] == FREE)
        + int(kind[i, j - 1, k] == FREE)
        + int(kind[i, j, k + 1] == FREE)
        + int(kind[i, j, k - 1] == FREE)
    )
    rhs[i, j, k] = wp.vec2(-_net(star, i, j, k), 1.0 / float(wp.max(1, n)))


@wp.kernel
def _sor(
    rhs: wp.array3d(dtype=wp.vec2),
    phi: wp.array3d(dtype=float),
    relax: float,
    color: int,
):
    a, j, k = wp.tid()
    i = 2 * a + ((j + k + color) & 1)
    if i >= phi.shape[0]:
        return
    data = rhs[i, j, k]
    if data[1] > 0.0:
        b = (
            phi[i + 1, j, k]
            + phi[i - 1, j, k]
            + phi[i, j + 1, k]
            + phi[i, j - 1, k]
            + phi[i, j, k + 1]
            + phi[i, j, k - 1]
        )
        p = phi[i, j, k]
        phi[i, j, k] = p + relax * ((b + data[0]) * data[1] - p)


@wp.kernel
def _project(
    kind: wp.array3d(dtype=int),
    star: wp.array3d(dtype=wp.vec3),
    phi: wp.array3d(dtype=float),
    face: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    v = star[i, j, k]
    if kind[i, j, k] == FREE:
        p = phi[i, j, k]
        if kind[i + 1, j, k] == FREE:
            v[0] += p - phi[i + 1, j, k]
        if kind[i, j + 1, k] == FREE:
            v[1] += p - phi[i, j + 1, k]
        if kind[i, j, k + 1] == FREE:
            v[2] += p - phi[i, j, k + 1]
    face[i, j, k] = v


@wp.kernel
def _centres(
    kind: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    h: float,
    counts: wp.array(dtype=int),
    velocity: wp.array3d(dtype=wp.vec3),
):
    i, j, k = wp.tid()
    v = wp.vec3(0.0)
    if kind[i, j, k] == FREE:
        v = 0.5 * (
            face[i, j, k]
            + wp.vec3(face[i - 1, j, k][0], face[i, j - 1, k][1], face[i, j, k - 1][2])
        )
        # Quantise the maximum divergence upward in 0.001 /s increments.
        e = 1000.0 * wp.abs(_net(face, i, j, k)) / h
        if wp.isfinite(e) and e < 2.0e9:
            wp.atomic_max(counts, 4, int(wp.ceil(e)))
        else:
            wp.atomic_max(counts, 4, 2000000000)
    velocity[i, j, k] = v


@wp.kernel
def _meter(
    section: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    q: wp.array(dtype=wp.float64),
):
    i, j, k = wp.tid()
    code = section[i, j, k]
    if code > 0:
        axis = wp.where(code == 3, 2, 0)
        # Equal FP32 contributions to each port sum exactly at this scale.
        wp.atomic_add(q, code - 1, wp.float64(face[i, j, k][axis]))


class Slate:
    """Small device results side by side. One copy brings them all to the host.

    A host read waits for everything in the queue and, on a shared GPU, for
    the next turn of this process. That wait can outlast the work itself.
    """

    HOST = {
        wp.int32: np.int32,
        wp.int64: np.int64,
        wp.float32: np.float32,
        wp.float64: np.float64,
    }

    def __init__(self, device, size=1024):
        self.memory = wp.zeros(size, dtype=wp.uint8, device=device)
        self.used = 0

    def array(self, count, dtype):
        a = wp.array(
            ptr=self.memory.ptr + self.used,
            dtype=dtype,
            shape=count,
            device=self.memory.device,
        )
        a._ref = self.memory
        self.used += -(-a.capacity // 8) * 8
        if self.used > self.memory.size:
            raise ValueError("Too many results on one slate")
        return a

    def read(self):
        """Host values at this moment, looked up by their device array."""
        data = self.memory.numpy().tobytes()
        start = self.memory.ptr
        return lambda a: np.frombuffer(
            data, self.HOST[a.dtype], count=a.size, offset=a.ptr - start
        )


class Fluid:
    def __init__(self, box=Chamber(), *, device=None):
        self.box = box
        self.device = wp.get_device(device)

        def field(dtype):
            return wp.zeros(box.shape, dtype=dtype, device=self.device)

        self.solid = field(int)
        self.kind = field(int)
        self.section = field(int)
        self.phi = field(float)
        self.rhs = field(wp.vec2)
        self.star, self.face, self.velocity = (field(wp.vec3) for _ in range(3))
        self.slate = Slate(self.device)
        self.counts = self.slate.array(5, int)
        self.tests = [self.slate.array(5, int) for _ in range(7)]
        self.flowmeter = self.slate.array(3, wp.float64)
        self.start = field(float)
        self.rounds = 1  # needed by the last step
        self.first = True
        self.revision = 0
        self.graph = None
        self.origin = wp.vec3(*box.lower)
        self.block = 12
        self.relax = 2.0 / (1 + math.sin(math.pi / (max(box.shape) * 1.1)))

    def _launch(self, fn, *args, shape=None):
        wp.launch(
            fn,
            dim=shape or self.box.shape,
            inputs=list(args),
            device=self.device,
            record_tape=False,
        )

    def _iterations(self, initial=False):
        n, m, depth = self.box.shape
        for _ in range(2 if initial else self.block):
            for color in range(2):
                self._launch(
                    _sor,
                    self.rhs,
                    self.phi,
                    1.0 if initial else self.relax,
                    color,
                    shape=((n + 1) // 2, m, depth),
                )

    def _solve(self, blocks):
        if not self.device.is_cuda:
            for _ in range(blocks):
                self._iterations()
            return
        if self.graph is None:
            with wp.ScopedCapture(device=self.device) as cap:
                self._iterations()
            self.graph = cap.graph
        for _ in range(blocks):
            wp.capture_launch(self.graph)

    def update(self, stock, bc, *, reset=False, iterations=None):
        if reset or self.first or (bc.rpm == 0 and bc.irrigation == 0):
            self.phi.zero_()
        self._boundary(stock, bc, self.star)
        self._balance(bc, reset, iterations)

    def _boundary(self, stock, bc, target):
        self.revision += 1
        if stock is not None:
            if stock.shape != self.box.shape:
                raise ValueError("Incompatible fluid grid")
            self.solid.assign(np.ascontiguousarray(stock, np.int32))
        self.counts.zero_()
        tip = wp.vec3(*bc.tip)
        mouth = wp.vec3(*(bc.mouth or (100.0, 100.0, 100.0)))
        h = self.box.pitch
        omega = bc.rpm * math.tau / 60
        raw = pump_ml_min(bc.rpm, RADIUS) * 1000 / 60
        self._launch(
            _walls, self.solid, self.origin, h, tip, mouth, self.kind, self.counts
        )
        self._launch(
            _faces,
            self.kind,
            self.origin,
            h,
            tip,
            mouth,
            omega,
            raw,
            self.counts,
            self.section,
            target,
        )
        q = 1000 / 60 / h**2
        self._launch(
            _impose,
            self.section,
            self.counts,
            wp.vec3(
                q * bc.irrigation, q * (bc.irrigation - bc.suction), q * bc.suction
            ),
            target,
        )

    def _right_hand_side(self):
        self._launch(_poisson, self.kind, self.star, self.rhs, self.phi)

    def _project_faces(self):
        self._launch(_project, self.kind, self.star, self.phi, self.face)

    def _relax(self, blocks, measure, check=None):
        """Sweep in rounds until the divergence test passes.

        Reading a test stalls the queue. Send as many rounds as the last step
        needed, each with its own test, and read them together. If fewer would
        have passed, go back to the start and stop there. The accepted field
        never depends on what was sent ahead. Returns the device results.
        """
        h = self.box.pitch
        more = math.ceil(10 / h / self.block)
        limit = round(140 / h)

        def attempt(plan):
            tests = [*self.tests[: len(plan) - 1], self.counts]
            for n, counts in zip(plan, tests, strict=True):
                self._solve(n)
                self._project_faces()
                counts[4:5].zero_()
                self._launch(_centres, self.kind, self.face, h, counts, self.velocity)
            measure()
            values = self.slate.read()
            return values, [float(values(t)[4]) * 0.001 for t in tests]

        # The additive constant is arbitrary in *each* isolated fluid pocket.
        # Removing/adding a cell with a different constant can amplify the
        # red/black mode on every topology change. Smooth at unit relaxation
        # before accelerating, then retry from a fresh gauge on stagnation.
        self._iterations(initial=True)
        self.iterations = 2
        self.restarted = False
        plan = [blocks]
        while (
            len(plan) < self.rounds
            and not self.first
            and self.iterations + sum(plan) * self.block < limit
        ):
            plan.append(more)
        if len(plan) > 1:
            wp.copy(self.start, self.phi)
        values, peaks = attempt(plan)
        if check is not None:
            check(values(self.counts))
        enough = next((n for n, x in enumerate(peaks, 1) if x <= 1.0), len(plan))
        if enough < len(plan):
            wp.copy(self.phi, self.start)
            plan = plan[:enough]
            values, peaks = attempt([sum(plan)])
        rounds = len(plan)
        self.iterations += sum(plan) * self.block
        while True:
            self.peak = peaks[-1]
            if self.peak <= 1.0:
                self.rounds = min(rounds, len(self.tests) + 1)
                return values
            if self.iterations >= limit and not self.restarted:
                self.restarted = True
                blocks = self._stalled()
            elif self.iterations >= round(450 / h):
                blocks = self._exhausted()
            else:
                blocks = more
            values, peaks = attempt([blocks])
            self.iterations += blocks * self.block
            rounds += 1

    def _stalled(self):
        """Start over from a fresh gauge. Returns the blocks of the next round."""
        self.phi.zero_()
        self._iterations(initial=True)
        self.iterations += 2
        return math.ceil(100 / self.box.pitch / self.block)

    def _exhausted(self):
        """The sweeps have run out. Returns the blocks of the next round, if any."""
        raise FloatingPointError(f"Unresolved flow divergence {self.peak:g} /s")

    def _balance(self, bc, reset, iterations):
        h = self.box.pitch
        self._right_hand_side()
        # Reset and topology changes converge more slowly than warm starts.
        if iterations is None:
            iterations = round((100 if reset or self.first else 12) / h)

        def measure():
            self.flowmeter.zero_()
            self._launch(_meter, self.section, self.face, self.flowmeter)

        def check(counts):
            if min(counts[:2]) <= 0 or (bc.suction and not counts[2]):
                raise ValueError("No open flow boundary")

        values = self._relax(math.ceil(iterations / self.block), measure, check)
        self.first = False
        self.bc = bc
        self.water_mm3 = int(values(self.counts)[3]) * h**3
        self.flux = values(self.flowmeter) * h * h * 0.06
        if not np.allclose(
            self.flux,
            [bc.irrigation, bc.irrigation - bc.suction, bc.suction],
            rtol=1.0e-6,
            atol=1.0e-10,
        ):
            raise RuntimeError("Integrated boundary flow does not match the open faces")

    def seed(self, parent):
        """Mark fresh water for `Inlet`, if it enters elsewhere than at -x."""

    def check(self):
        kind, section = self.kind.numpy(), self.section.numpy()
        face = self.face.numpy()
        if not np.isfinite(face).all():
            raise FloatingPointError("Non-finite current")
        leak = 0.0
        div = np.zeros(kind.shape, float)
        for d in range(3):
            v = face[..., d].astype(float)
            onwall = (kind != FREE) | (np.roll(kind, -1, axis=d) != FREE)
            if d == 0:
                onwall &= (section != 1) & (section != 2)
            if d == 2:
                onwall &= section != 3
            leak = max(leak, float(abs(v[onwall]).max(initial=0.0)))
            div += v - np.roll(v, 1, axis=d)
        q = [
            float(
                face[..., axis][section == i].sum(dtype=float)
                * self.box.pitch**2
                * 0.06
            )
            for i, axis in [(1, 0), (2, 0), (3, 2)]
        ]
        return Flux(*q, float(abs(div[kind == FREE]).max() / self.box.pitch), leak)
