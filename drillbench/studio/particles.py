"""Deterministic weighted point-particle transport on the projected MAC field."""

import math

import numpy as np

from ..engine import wp
from .cloud import DEPOSITED, SUSPENDED, ASPIRATED, EXITED
from .current import FREE, STOCK, WALL, TUBE, BURR, BORE, POCKET
from .saline import NU, MU, RHO, GRAVITY

CAP = 100000000  # integer units of the cell's admissible material volume
DENSE = 95000000  # immobile bed when >95% of the packing allowance is settled


@wp.func
def _cell(p: wp.vec3, origin: wp.vec3, h: float):
    q = (p - origin) / h
    return wp.vec3i(
        int(wp.floor(q[0])) + 1, int(wp.floor(q[1])) + 1, int(wp.floor(q[2])) + 1
    )


@wp.func
def _centre(c: wp.vec3i, origin: wp.vec3, h: float):
    return origin + (wp.vec3(float(c[0]), float(c[1]), float(c[2])) - wp.vec3(0.5)) * h


@wp.func
def _id(c: wp.vec3i, ny: int, nz: int):
    return (c[0] * ny + c[1]) * nz + c[2]


@wp.func
def _decode(code: int, ny: int, nz: int):
    return wp.vec3i(code / (ny * nz), (code / nz) % ny, code % nz)


@wp.func
def _at(a: wp.array3d(dtype=int), c: wp.vec3i):
    return a[c[0], c[1], c[2]]


@wp.func
def _neighbor(c: wp.vec3i, j: int):
    q = c
    q[j / 2] += 2 * (j % 2) - 1
    return q


@wp.kernel
def _distances(
    kind: wp.array3d(dtype=int),
    prev: wp.array3d(dtype=int),
    dest: wp.array3d(dtype=int),
    first: int,
):
    # Shortest 6-connected exit via cells of this instrument only. The initial
    # unresolved tooth gap is never allowed to connect across residual stock.
    i, j, k = wp.tid()
    code = kind[i, j, k]
    if code == POCKET:
        code = BURR
    if code != BURR and code != TUBE:
        return
    if first == 0 and prev[i, j, k] > 0:
        dest[i, j, k] = prev[i, j, k]
        return
    c = wp.vec3i(i, j, k)
    out = int(0)
    for d in range(6):
        q = _neighbor(c, d)
        mat = _at(kind, q)
        if mat == POCKET:
            mat = BURR
        if out == 0:
            if mat == FREE:
                out = _id(q, kind.shape[1], kind.shape[2])
            elif first == 0 and mat == code:
                out = _at(prev, q)
    dest[i, j, k] = out


@wp.func
def _unblock(
    kind: wp.array3d(dtype=int),
    dest: wp.array3d(dtype=int),
    c: wp.vec3i,
    towards: wp.vec3,
):
    # /2 positions are voxel centres, including fractions still labelled solid.
    # Select only a face touching the cavity on the cutter side of that voxel.
    code = _at(kind, c)
    result = int(0)
    if code == STOCK:
        best = float(-1.0e-6)
        for d in range(6):
            q = _neighbor(c, d)
            mat = _at(kind, q)
            score = towards[d / 2] * float(2 * (d % 2) - 1)
            if score > best and (mat == FREE or mat == BURR or mat == POCKET):
                if mat == FREE:
                    result = _id(q, kind.shape[1], kind.shape[2])
                    best = score
                elif _at(dest, q) > 0:
                    result = _at(dest, q)
                    best = score
    elif code == BURR or code == TUBE or code == POCKET:
        result = _at(dest, c)
    return result


@wp.func
def _current(face: wp.array3d(dtype=wp.vec3), c: wp.vec3i, r: wp.vec3):
    # Linear normal speed in a cell. Continuous normal trace, exact MAC
    # divergence. No interpolation through the opposite side of a wall.
    i = c[0]
    j = c[1]
    k = c[2]
    lo = wp.vec3(face[i - 1, j, k][0], face[i, j - 1, k][1], face[i, j, k - 1][2])
    return lo + wp.cw_mul(face[i, j, k] - lo, r)


@wp.func
def _skin(face: wp.array3d(dtype=wp.vec3), c: wp.vec3i, h: float):
    u = _current(face, c, wp.vec3(0.5))
    return 2.0 * MU * wp.length(wp.vec2(u[0], u[1])) / h


@wp.func
def _drag(speed: float, d: float, beta: float):
    re = speed * d / NU
    if re < 1000.0:
        return beta * (1.0 + 0.15 * wp.pow(re, 0.687))
    return beta * (0.44 / 24.0) * re


@wp.func
def _decay(t: float):
    # A low-order expansion avoids cancellation in 1-exp(-t).
    if t < 0.001:
        return t * (1.0 - 0.5 * t + t * t / 6.0)
    return 1.0 - wp.exp(-t)


@wp.func
def _cross(
    p: wp.vec3,
    step: wp.vec3,
    v: wp.vec3,
    c: wp.vec3i,
    h: float,
    origin: wp.vec3,
    kind: wp.array3d(dtype=int),
    section: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    tau: float,
    settles: bool,
    still: bool,
    d: float,
    bed: wp.array(dtype=wp.int64),
):
    # Ordered segment/face intersections. The substep is shorter than one
    # cell on each axis. Remaining motion can slide along a wall.
    hit = int(SUSPENDED)
    point = wp.vec3(p)
    remaining = wp.vec3(step)
    vel = wp.vec3(v)
    cell = wp.vec3i(c)
    for _ in range(3):
        half = h * 0.5
        center = _centre(cell, origin, h)
        t = float(2.0)
        axis = int(-1)
        direction = int(0)
        for j in range(3):
            move = remaining[j]
            if wp.abs(move) > 1.0e-9:
                s = wp.where(move > 0.0, 1, -1)
                frac = (center[j] + float(s) * half - point[j]) / move
                if frac >= -1.0e-4 and frac <= 1.0 and frac < t:
                    t = wp.max(0.0, frac)
                    axis = j
                    direction = s
        if axis >= 0 and hit == SUSPENDED:
            q = wp.vec3i(cell)
            q[axis] += direction
            mat = _at(kind, q)
            point += t * remaining
            remaining *= 1.0 - t
            # Only the settled part can support another bed layer. Suspended
            # material still travels through the bath at high concentration.
            blocked = bool(False)
            if mat == FREE and bed.shape[0] > 1:
                key = _id(q, kind.shape[1], kind.shape[2])
                blocked = bed[key] > wp.int64(DENSE)
            if mat == FREE and not blocked:
                cell = q
            elif direction == 1 and axis == 0 and _at(section, cell) == 2:
                hit = EXITED
            elif (
                direction == 1
                and axis == 2
                and _at(section, cell) == 3
                and d < 2.0 * BORE
            ):
                hit = ASPIRATED
            else:
                point[axis] = center[axis] + float(direction) * (0.4999 * h)
                remaining[axis] = 0.0
                vel[axis] = 0.0
                if (
                    axis == 2
                    and direction < 0
                    and (
                        mat == STOCK
                        or mat == WALL
                        or blocked
                        or (still and mat == BURR)
                    )
                    and settles
                    and _skin(face, cell, h) < tau
                ):
                    hit = DEPOSITED
    if hit == SUSPENDED:
        point += remaining
    if hit == SUSPENDED or hit == DEPOSITED:
        # Preserve the side chosen by the ordered tests despite FP32 round-off.
        center = _centre(cell, origin, h)
        for j in range(3):
            point[j] = wp.clamp(
                point[j], center[j] - 0.4999 * h, center[j] + 0.4999 * h
            )
    if hit != SUSPENDED:
        vel = wp.vec3(0.0)
    return point, vel, cell, hit


@wp.kernel
def _motion(
    start_us: int,
    stop_us: int,
    dt: float,
    parent_h: float,
    still: bool,
    origin: wp.vec3,
    h: float,
    tip: wp.vec3,
    kind: wp.array3d(dtype=int),
    route: wp.array3d(dtype=int),
    face: wp.array3d(dtype=wp.vec3),
    section: wp.array3d(dtype=int),
    release_us: wp.array(dtype=int),
    material: wp.array(dtype=wp.vec3),
    position: wp.array(dtype=wp.vec3),
    velocity: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    changed: wp.array(dtype=int),
    shift: wp.array(dtype=float),
    counter: wp.array(dtype=int),
    history: wp.array2d(dtype=wp.vec3),
    final_step: wp.array(dtype=int),
    bed: wp.array(dtype=wp.int64),
    hindrance: wp.array(dtype=float),
    ids: wp.array(dtype=int),
):
    a = ids[wp.tid()]
    state = status[a]
    if state >= ASPIRATED or release_us[a] > stop_us:
        return
    remaining = float(stop_us - wp.max(release_us[a], start_us)) * 0.000001
    data = material[a]
    d = data[0]
    rho = data[1]
    tau = data[2]
    p = position[a]
    v = velocity[a]
    c = _cell(p, origin, h)
    mat = _at(kind, c)
    if mat != FREE:
        # Ready only when the contact has a continuous exit to fluid.
        towards = tip - p
        if mat == STOCK and parent_h > h * 1.01:
            # A release belongs to the worn fraction of its own mechanical
            # cell. If that cell is subdivided, take the subcell on its face
            # toward the burr. Never search through another stock voxel.
            norm = wp.max(
                wp.abs(towards[0]), wp.max(wp.abs(towards[1]), wp.abs(towards[2]))
            )
            if norm > 1.0e-8:
                c = _cell(p + towards * (0.4999 * parent_h / norm), origin, h)
        target = _unblock(kind, route, c, towards)
        if _at(kind, c) == FREE:
            target = _id(c, kind.shape[1], kind.shape[2])
        if target == 0:
            status[a] = DEPOSITED
            velocity[a] = wp.vec3(0.0)
            return
        c = _decode(target, kind.shape[1], kind.shape[2])
        x = _centre(c, origin, h)
        if state < 0:
            shift[a] = wp.length(x - p)
        p = x
        state = SUSPENDED
    elif state == DEPOSITED:
        below = kind[c[0], c[1], c[2] - 1]
        support = bool(False)
        if bed.shape[0] > 1 and below == FREE:
            support = bed[_id(c, kind.shape[1], kind.shape[2]) - 1] > wp.int64(DENSE)
        if below == STOCK or below == WALL or support or (still and below == BURR):
            if _skin(face, c, h) < tau:
                return
            # Above threshold, displace the packet into the wall-adjacent fluid.
            p[2] = _centre(c, origin, h)[2] - 0.5 * h + wp.min(0.5 * h, d)
        state = SUSPENDED
        wp.atomic_add(counter, 1, 1)
    state = SUSPENDED
    gravity = wp.vec3(0.0, 0.0, (RHO / rho - 1.0) * GRAVITY)
    beta = 18.0e6 * MU / (rho * d * d)
    guard = int(0)
    while remaining > 1.0e-9 and state == SUSPENDED:
        guard += 1
        if guard > 4096:
            wp.atomic_add(counter, 0, 1)
            break
        if history.shape[1] > 1:
            history[a, guard % history.shape[1]] = p
        r = (p - _centre(c, origin, h)) / h + wp.vec3(0.5)
        u = _current(face, c, r)
        slip = wp.length(v - u)
        # H = (1-phi)^n is the reduction in terminal slip. Evaluate
        # the entire isolated nonlinear drag at slip/H, not just its
        # Stokes prefactor. At zero volume fraction the original law holds.
        gain = float(1.0)
        if hindrance.shape[0] > 1:
            gain = hindrance[_id(c, kind.shape[1], kind.shape[2])]
        k0 = gain * _drag(slip * gain, d, beta)
        maxspeed = wp.max(wp.length(v), wp.length(u) + wp.length(gravity) / beta)
        step = wp.min(remaining, wp.min(dt, 0.45 * h / wp.max(1.0, maxspeed)))
        # Resolve the initial nonlinear drag transient. Stiff Stokes relaxation
        # and constant gravity are integrated in closed form at frozen drag.
        if slip / k0 > 0.005 * h and k0 > 1.1 * beta * gain:
            step = wp.min(step, 0.35 / k0)
        mid = v + _decay(0.5 * k0 * step) * (u + gravity / k0 - v)
        drag = gain * _drag(wp.length(mid - u) * gain, d, beta)
        eq = u + gravity / drag
        dv = _decay(drag * step) * (eq - v)
        dx = eq * step - dv / drag
        x, w, n, hit = _cross(
            p,
            dx,
            v + dv,
            c,
            h,
            origin,
            kind,
            section,
            face,
            tau,
            rho > RHO,
            still,
            d,
            bed,
        )
        p = x
        v = w
        c = n
        state = hit
        remaining -= step
    if state == ASPIRATED and history.shape[1] > 1:
        final_step[a] = guard
    if state != status[a]:
        changed[a] = stop_us - int(remaining * 1.0e6)
    if guard == 0 and state == SUSPENDED:
        center = _centre(c, origin, h)
        for j in range(3):
            p[j] = wp.clamp(p[j], center[j] - 0.4999 * h, center[j] + 0.4999 * h)
    position[a] = p
    velocity[a] = v
    status[a] = state


@wp.kernel
def _read_history(
    history: wp.array2d(dtype=wp.vec3),
    last: wp.array(dtype=int),
    position: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    out: wp.array2d(dtype=wp.vec3),
):
    i, j = wp.tid()
    a = ids[i]
    n = history.shape[1]
    if last[a] == 0:
        out[i, j] = wp.vec3(0.0)
        return
    step = wp.max(1, last[a] - n + 1 + j)
    if j == n:
        out[i, j] = position[a]
    else:
        out[i, j] = history[a, step % n]


@wp.kernel
def _append(first: int, start: int, ids: wp.array(dtype=int)):
    i = wp.tid()
    ids[start + i] = first + i


@wp.kernel
def _unfinished(
    status: wp.array(dtype=int), ids: wp.array(dtype=int), flags: wp.array(dtype=int)
):
    i = wp.tid()
    flags[i] = int(status[ids[i]] < ASPIRATED)


@wp.kernel
def _keep(
    ids: wp.array(dtype=int),
    flags: wp.array(dtype=int),
    prefix: wp.array(dtype=int),
    out: wp.array(dtype=int),
):
    i = wp.tid()
    if flags[i] > 0:
        out[prefix[i] - 1] = ids[i]


class Roster:
    """Released packets that can still move, in order of release.

    What has left through the portal or the tube never comes back. It is
    dropped now and then, so late intervals do not sort a million finished
    packets. The order of the others decides which packet of a crowded cell
    gives way and is kept.
    """

    EVERY = 64

    def __init__(self, status):
        self.status = status
        n = max(1, status.size)
        self.ids, self.spare, self.flags, self.prefix = (
            wp.empty(n, dtype=int, device=status.device) for _ in range(4)
        )
        self.count = self.seen = self.age = 0

    def _launch(self, kernel, n, *args):
        wp.launch(
            kernel, n, inputs=list(args), device=self.status.device, record_tape=False
        )

    def sync(self, end):
        if end < self.seen:
            self.count = self.seen = 0
        if end > self.seen:
            self._launch(_append, end - self.seen, self.seen, self.count, self.ids)
            self.count += end - self.seen
            self.seen = end

    def drop_finished(self):
        self.age += 1
        n = self.count
        if self.age < self.EVERY or not n:
            return
        self.age = 0
        self._launch(_unfinished, n, self.status, self.ids, self.flags)
        wp.utils.array_scan(self.flags[:n], self.prefix[:n])
        self._launch(_keep, n, self.ids, self.flags, self.prefix, self.spare)
        self.ids, self.spare = self.spare, self.ids
        self.count = int(self.prefix[n - 1 : n].numpy()[0])


class Particles:
    def __init__(self, water, source, *, parent_h=0.0):
        self.parent_h = float(parent_h)
        self.previous_tip = None
        self.revision = -1
        self.water = water
        self.kind = water.kind
        self.source = source
        self.end = 0
        self.time_us = 0
        self.device = water.device
        self.route = None
        if np.any(np.abs(source.position_mm) >= np.abs(water.box.lower)):
            raise ValueError("Release outside the chamber")

        def array(values, dtype):
            return wp.array(values, dtype=dtype, device=self.device)

        self.position = array(source.position_mm, wp.vec3)
        self.velocity = array(source.velocity_mm_s, wp.vec3)
        self.release_us = array(np.rint(source.time_s * 1.0e6), int)
        self.material = array(
            np.column_stack((source.diameter_mm, source.density, source.critical_pa)),
            wp.vec3,
        )
        self.status = array(np.full(source.time_s.size, -1), int)
        self.roster = Roster(self.status)
        self.changed = wp.zeros(source.time_s.size, dtype=int, device=self.device)
        self.shift = wp.zeros(source.time_s.size, dtype=float, device=self.device)
        self.counter = wp.zeros(2, dtype=int, device=self.device)
        self.paths = [
            wp.zeros(water.box.shape, dtype=int, device=self.device) for _ in range(2)
        ]
        self.graph = None
        self.bed = wp.zeros(1, dtype=wp.int64, device=self.device)
        self.hindrance = wp.ones(1, dtype=float, device=self.device)
        self.history = wp.empty((1, 1), dtype=wp.vec3, device=self.device)
        self.final_step = wp.empty(1, dtype=int, device=self.device)

    def record_arrivals(self):
        """Keep up to 12 real particle substeps within each final carrier solve."""
        n = max(1, len(self.source.time_s))
        self.history = wp.empty((n, 12), dtype=wp.vec3, device=self.device)
        self.final_step = wp.zeros(n, dtype=int, device=self.device)

    def arrivals(self, ids):
        steps = self.history.shape[1] + 1
        if not len(ids):
            return np.empty((0, steps, 3), np.float32)
        if steps <= 2 or np.min(ids) < 0 or np.max(ids) >= self.end:
            raise ValueError("Invalid arrival history")
        out = wp.empty((len(ids), steps), dtype=wp.vec3, device=self.device)
        selected = wp.array(ids, dtype=int, device=self.device)
        wp.launch(
            _read_history,
            (len(ids), steps),
            inputs=[self.history, self.final_step, self.position, selected, out],
            device=self.device,
            record_tape=False,
        )
        return out.numpy().copy()

    def _prepare(self):
        b = self.water.box
        for step in range(math.ceil(4 / b.pitch)):
            self.route = self.paths[step % 2]
            wp.launch(
                _distances,
                b.shape,
                inputs=[
                    self.kind,
                    self.paths[1 - step % 2],
                    self.route,
                    int(step == 0),
                ],
                device=self.device,
                record_tape=False,
            )

    def _paths(self):
        if not self.device.is_cuda:
            self._prepare()
            return
        if self.graph is None:
            wp.load_module(module=__name__, device=self.device)
            with wp.ScopedCapture(device=self.device) as capture:
                self._prepare()
            self.graph = capture.graph
        wp.capture_launch(self.graph)

    def advance(self, begin, stop, dt, *, moving=False):
        water = self.water
        start_us = round(begin * 1.0e6)
        end_us = round(stop * 1.0e6)
        if not (
            start_us == self.time_us < end_us
            and 0 < dt <= 0.01
            and end_us - start_us <= 100000
        ):
            raise ValueError("Non-contiguous particle interval")
        self.time_us = end_us
        self.end = self.source.end(stop)
        if not self.end:
            return
        if self.revision != water.revision:
            self._paths()
            self.revision = water.revision
        # A pose held for several liquid steps can still be travelling.
        still = (
            not moving
            and water.bc.rpm == 0
            and (self.previous_tip is None or self.previous_tip == water.bc.tip)
        )
        self.previous_tip = water.bc.tip
        args = [
            start_us,
            end_us,
            dt,
            self.parent_h,
            still,
            water.origin,
            water.box.pitch,
            wp.vec3(*water.bc.tip),
            self.kind,
            self.route,
            water.face,
            water.section,
            self.release_us,
            self.material,
            self.position,
            self.velocity,
            self.status,
            self.changed,
            self.shift,
            self.counter,
            self.history,
            self.final_step,
            self.bed,
            self.hindrance,
        ]
        roster = self.roster
        roster.sync(self.end)
        roster.drop_finished()
        wp.launch(
            _motion,
            roster.count,
            inputs=[*args, roster.ids],
            device=self.device,
            record_tape=False,
        )
