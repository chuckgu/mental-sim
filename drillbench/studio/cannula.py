"""Swept collision detection for the finite-speed vertical lavage cannula.

Fixture coordinates in millimetres. Each accepted mechanical segment is
linear in time. The tube and shaft both extend up out of the water.
"""

from dataclasses import dataclass
import math
import numpy as np

from .current import OUTER, SHAFT, BORE
from .lamina import RADIUS, TOP

PORTAL = (5.6, 1.5, 3.4)
SPEED = 50.0  # synthetic positioning limit, mm/s
EPS = 1.0e-10


def shaft_gap(point, tip):
    return math.hypot(point[0] - tip[0], point[1] - tip[1]) - OUTER - SHAFT


def _first(a, b, f):
    """First entry into a convex squared-distance sublevel on [a,b].

    f returns distance squared less radius squared, and half the derivative.
    A tangent is allowed. Stay on the exterior side to avoid roundoff creep.
    """
    y, s = f(a)
    if y < -EPS:
        return a
    if s >= 0.0 or b <= a:
        return None
    if f(b)[1] > 0:
        lo, hi = a, b
        for _ in range(40):
            m = 0.5 * (lo + hi)
            if f(m)[1] < 0:
                lo = m
            else:
                hi = m
        b = hi
    if f(b)[0] >= -EPS:
        return None
    for _ in range(44):
        m = 0.5 * (a + b)
        if f(m)[0] >= 0.0:
            a = m
        else:
            b = m
    return a


def intercept(p, q, tip0, tip1):
    """Minkowski test on relative segments, including the rounded burr edge."""
    x, y, z = (float(v - a) for v, a in zip(p, tip0, strict=True))
    dx = q[0] - tip1[0] - x
    dy = q[1] - tip1[1] - y
    dz = q[2] - tip1[2] - z
    step = dx * dx + dy * dy
    t = max(0.0, min(1.0, -(x * dx + y * dy) / step)) if step else 0.0
    nearest = (x + t * dx) ** 2 + (y + t * dy) ** 2
    if nearest >= (OUTER + RADIUS) ** 2 - EPS:
        return None

    def shaft(t):
        u, v = x + t * dx, y + t * dy
        return u * u + v * v - (OUTER + SHAFT) ** 2, u * dx + v * dy

    def sphere(t):
        u, v, w = x + t * dx, y + t * dy, max(0.0, z + t * dz)
        r = math.hypot(u, v)
        arm = max(0.0, r - OUTER)
        return arm * arm + w * w - RADIUS**2, (
            arm / r * (u * dx + v * dy) if arm else 0.0
        ) + w * dz

    hits = []
    if nearest < (OUTER + SHAFT) ** 2 - EPS:
        a = _first(0.0, 1.0, shaft)
        if a is not None:
            hits.append((a, "shaft"))
    if min(z, z + dz) < RADIUS:
        a = _first(0.0, 1.0, sphere)
        if a is not None:
            hits.append((a, "burr"))
    return min(hits) if hits else None


class Roof:
    """Highest remaining stock face per column, including unopened basal cells.

    The tube extends upwards, so the highest occupied voxel suffices even
    when a column has internal gaps. Its horizontal footprint is a square.
    """

    def __init__(self, grid, solid):
        self.half = grid.h * 0.5
        self.x, self.y, z = (a - b for a, b in zip(grid.axes, TOP, strict=True))
        self.upper = np.max(np.where(solid, z + self.half, -np.inf), axis=2)
        self.upper[np.abs(self.upper) < EPS] = 0.0
        self.high = float(self.upper.max())

    def hit(self, p, q):
        z = float(p[2])
        bottom = min(z, q[2])
        if bottom >= self.high - EPS:
            return None
        dx, dy, dz = (float(v - a) for a, v in zip(p, q, strict=True))
        h = self.half
        # Swept bounding box first. Only then intersect the true rounded
        # square of each candidate against the vertical extent of the tube.
        r = h + OUTER
        i, j = np.nonzero(
            (self.upper > bottom + EPS)
            & (self.x[:, None] > min(p[0], q[0]) - r)
            & (self.x[:, None] < max(p[0], q[0]) + r)
            & (self.y > min(p[1], q[1]) - r)
            & (self.y < max(p[1], q[1]) + r)
        )
        first = None
        for a, b in zip(i, j, strict=True):
            x, y = float(p[0] - self.x[a]), float(p[1] - self.y[b])
            top = float(self.upper[a, b])
            lo, hi = 0.0, 1.0 if first is None else first
            if dz < 0:
                lo = max(lo, (top - z) / dz)
            if dz > 0:
                hi = min(hi, (top - z) / dz)
            if lo >= hi:
                continue

            def gap(t):
                u, v = x + t * dx, y + t * dy
                u -= max(-h, min(h, u))
                v -= max(-h, min(h, v))
                return u * u + v * v - OUTER**2, u * dx + v * dy

            t = _first(lo, hi, gap)
            if t is not None:
                first = t
                if t == 0.0:
                    break
        return first


def _mix(a, b, t):
    if t == 1.0:
        return b
    return tuple(float(x + t * (y - x)) for x, y in zip(a, b, strict=True))


@dataclass(slots=True)
class Cannula:
    """A blocked translation is held until the goal changes.

    Hits initiated by the cutter end the attempt. Report the time of impact
    separately from the last complete liquid step.
    """

    mouth: tuple = PORTAL
    contacts: int = 0
    contact_s: float = 0.0
    cause: str | None = None
    blocked: tuple | None = None
    failure_s: float | None = None
    impact_tip: tuple | None = None
    time_s: float = 0.0
    distance_mm: float = 0.0
    first_contact_s: float | None = None

    @property
    def failed(self):
        return self.failure_s is not None

    def _touch(self, kind, when):
        if self.blocked is None:
            self.contacts += 1
            if self.first_contact_s is None:
                self.first_contact_s = when
        self.cause = kind

    def _wait(self, seconds, tip0, tip1):
        if seconds <= 1.0e-14:
            return
        hit = intercept(self.mouth, self.mouth, tip0, tip1)
        if hit is not None:
            t, kind = hit
            seconds *= t
            self.failure_s = self.time_s + seconds
            self.impact_tip = tuple(map(float, _mix(tip0, tip1, t)))
            self._touch(kind, self.failure_s)
        if self.blocked is not None:
            self.contact_s += seconds
        self.time_s += seconds

    def move(self, seconds, goal, tip0, tip1, roof):
        if self.failed:
            return
        if goal != self.blocked:
            self.blocked = None
        p = self.mouth
        length = math.dist(p, goal)
        if self.blocked is not None or length <= EPS:
            self._wait(seconds, tip0, tip1)
            return
        # Split when the target is reached inside the liquid interval.
        duration = min(seconds, length / SPEED)
        q = _mix(p, goal, min(1.0, seconds * SPEED / length))
        tip = _mix(tip0, tip1, duration / seconds)
        hit = intercept(p, q, tip0, tip)
        if roof is not None:
            stock = roof.hit(p, q)
            if stock is not None and (hit is None or stock < hit[0]):
                hit = stock, "stock"
        if hit is not None:
            t, kind = hit
            duration *= t
            q = _mix(p, q, t)
            tip = _mix(tip0, tip, t)
            self._touch(kind, self.time_s + duration)
            self.blocked = goal
        self.mouth = q
        self.distance_mm += math.dist(p, q)
        self.time_s += duration
        self._wait(seconds - duration, tip, tip1)


class Path:
    """Interpolate the accepted arm trajectory at every liquid interval."""

    def __init__(self, bath):
        self.tape = bath.tape
        self.times = bath.times
        self.xyz = np.vstack((bath.tip0, self.tape.trial.samples["tip_mm"] - TOP))
        self.gates = np.unique(self.tape.unsealed)
        self.i = 0
        self.tool = None
        self.goal = None
        self.roof = None
        self.tag = None
        self.stock = None
        self.box = bath.fluid.box
        self.axes = tuple(a.ravel().astype(np.float32) for a in self.box.xyz)
        self.occluded_s = 0.0
        self.active_s = 0.0

    @property
    def mouth(self):
        return self.tool.mouth if self.tool is not None else None

    @property
    def failed(self):
        return self.tool is not None and self.tool.failed

    def command(self, point, now):
        if self.tool is None and point is not None:
            self.tool = Cannula(time_s=now * 1.0e-6)
        self.goal = point if point is not None else PORTAL

    def _tip(self, us):
        i = self.i
        if i == len(self.times) - 1:
            return self.xyz[i]
        start = self.times[i]
        return self.xyz[i] + ((us - start) / (self.times[i + 1] - start)) * (
            self.xyz[i + 1] - self.xyz[i]
        )

    @property
    def moving(self):
        return (
            self.tool is not None
            and self.tool.blocked != self.goal
            and math.dist(self.mouth, self.goal) > EPS
        )

    def open_bore(self, tip):
        # When pressed flush against stock, the mouth may have no open
        # liquid face. An imposed nonzero sink would be impossible.
        if self.mouth is None or self.mouth[2] > self.box.pitch + max(
            0.0, tip[2] + RADIUS
        ):
            return True
        if self.mouth[2] > self.box.pitch and shaft_gap(self.mouth, tip) > 0.5:
            return True
        x, y, z = self.axes
        a, b, c = map(np.float32, self.mouth)
        k = np.searchsorted(z, c) - 1
        i = np.flatnonzero(np.abs(x - a) < BORE)
        j = np.flatnonzero(np.abs(y - b) < BORE)
        r2 = (x[i, None] - a) ** 2 + (y[j] - b) ** 2
        free = (r2 < BORE * BORE) & ~self.stock[i[:, None], j, k]
        u, v, w = map(np.float32, tip)
        r2 = (x[i, None] - u) ** 2 + (y[j] - v) ** 2
        return bool((free & (r2 + (z[k] - w) ** 2 >= RADIUS**2)).any())

    def step(self, start, stop):
        if self.tool is None:
            return
        # Sweep every accepted servo segment, even when dt_mech < dt_water.
        while start < stop:
            while self.i + 1 < len(self.times) and self.times[self.i + 1] <= start:
                self.i += 1
            i = self.i
            end = min(stop, int(self.times[i + 1])) if i + 1 < len(self.times) else stop
            roof = None
            if min(self.goal[2], self.mouth[2]) < 0.0:
                # The closed bottom layer may open even if a partial cutting
                # cell already disappeared. Never infer depth from the tool.
                tag = (
                    int(self.tape.ends[i - 1]) if i else 0,
                    int(np.searchsorted(self.gates, i, side="right")),
                )
                if self.tag != tag:
                    self.roof = Roof(
                        self.tape.trial.world.grid, self.tape.solid(i, fluid=True)
                    )
                    self.tag = tag
                roof = self.roof
            self.tool.move(
                (end - start) * 1.0e-6,
                self.goal,
                self._tip(start),
                self._tip(end),
                roof,
            )
            if self.failed:
                return
            start = end
