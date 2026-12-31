"""CPU-only laminar policy comparison. No full task, image or fluid state.

Policies see the planned planes, noisy wrist and spindle samples and the
encoder position. The separate Recorder has no controller-facing methods.
Distances are in the tool-aligned grid relative to TOP.
"""

from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.sweep import Action, DT

from .breakthrough_signal import PACKET, lag, rolling
from .wedge_pose import stem_blocked

GAP = 0.6
AREA = 8.0
RATIO = 0.91
FINE = (0.45, 0.15, -0.15, -0.45, -0.75)
SPACING = 0.75


@dataclass(frozen=True)
class Alert:
    index: int
    center: np.ndarray


class Archive:
    def __init__(self, seed):
        self.wrist, self.spindle = (
            np.random.default_rng(key) for key in np.random.SeedSequence(seed).spawn(2)
        )

    def read(self, packet):
        p = packet.copy()
        p[:, 3:6] += self.wrist.normal(0, 0.05, (PACKET, 3))
        p[:, 6] += self.spindle.normal(0, 0.5, PACKET)
        return p


class Watch:
    """The fixed joint rule from first-opening/2, sampled at 500 Hz."""

    threshold = 2.4

    def __init__(self):
        self.saved = None
        self.samples = 0
        self.turned = False
        self.hardest = 0.0

    def alert(self, block):
        # At t=0 the tool is parked on the negative end. No later gate.
        future = np.maximum.accumulate(block[:, 1] >= 1.35) | self.turned
        self.turned = bool(future[-1])
        trace = block if self.saved is None else np.vstack([self.saved, block])
        self.saved = trace[-10:].copy()
        start = self.samples
        self.samples += len(block)
        p = rolling(trace[:, 6], 5)
        f = rolling(trace[:, 5], 5)
        score = p - lag(p, 5) + 10.0 * (lag(f, 5) - f)
        hits = np.flatnonzero(future & (score[-len(block) :] >= self.threshold))
        if len(hits):
            return Alert(int(hits[0] + start), block[hits[0], :3].copy())
        return None

    def faded(self, loads):
        # The first two 100 ms packets after turning were excluded in /2.
        mean = float(np.mean(loads[2:])) if len(loads) > 2 else 0.0
        drop = mean < RATIO * self.hardest
        self.hardest = max(self.hardest, mean)
        return drop


class Track:
    """Set points planned in the requested spindle frame. No true offset."""

    def __init__(self, wedge, mode):
        if mode not in ("flat", "along", "normal"):
            raise ValueError("Unknown path")
        self.w = wedge
        self.mode = mode
        self.slope = wedge.slopes[1, 1] if mode == "along" else 0.0
        self.scale = math.hypot(1.0, self.slope)

    def pose(self, y, margin):
        z = -self.w.thickness + self.slope * y + (RADIUS + margin) * self.scale
        return np.array([0.0, y, z])

    def passes(self):
        # Bulk size is chosen from the planned thickness. In the rotated
        # mount it is the length to the top along the new centreline.
        t = self.w.thickness
        if self.mode == "normal":
            upper, lower = self.w.normals
            t *= upper[2] / (upper @ lower)
        n = max(1, round((t / self.scale - SPACING) / SPACING))
        return [i * SPACING for i in range(n, 0, -1)]


def avoid(wedge, contact):
    """Estimate the opened side from a noisy signal sample and the planned normal.

    Travel on the other side. The original stop location anchors the height,
    even if the event was a false positive. No measurements of the opening.
    """
    n = wedge.normals[1]
    slope = wedge.slopes[1]
    hit = contact - RADIUS * n
    # A 0.5 mm pass has a circular section of radius 1.18 mm. Exclude
    # a 1.30 mm strip about the estimated hole. Move along a tangent,
    # then advance along the planned normal, not vertically through the rim.
    side = math.copysign(1.0, contact[1])
    x = contact[0]
    opposite = -1.5 * side
    if abs(hit[0]) > 0.30 and (abs(n[0]) >= abs(n[1]) or abs(contact[1]) < 0.5):
        x -= math.copysign(1.30, hit[0])
        outer = side * 1.5
    else:
        outer = contact[1] - 1.30 * side
    path = []
    for depth in (0.0, 0.30, 0.50):
        for y in [opposite, outer]:
            dz = slope @ (np.array([x, y]) - contact[:2])
            path.append(np.array([x, y, contact[2] + dz]) - depth * n)
        opposite, outer = outer, opposite
    return path


class Recorder:
    """First true hole and 8 mm² cutoff. The robot never receives either."""

    def __init__(self, face):
        self.face = face
        self.blocks = []

    def append(self, pose, time, area, fixed=None):
        self.blocks.append(
            np.column_stack((pose, time, area, area if fixed is None else fixed))
        )

    def read(self):
        return np.vstack(self.blocks)

    def finish(self):
        data = self.read()
        pos = data[:, :3]
        t, area, fixed = data[:, 3:].T
        depth = self.face.depth(pos)

        def first(level, opened=area):
            where = np.flatnonzero(opened + 1e-9 >= level)
            return int(where[0]) if len(where) else None

        def at(i):
            return None if i is None else float(t[i])

        def peak(i):
            return float(np.max(depth[: None if i is None else i + 1]))

        k = first(AREA)
        proj = first(AREA, fixed)
        return dict(
            first_s=at(first(1e-6)),
            target_s=at(k),
            peak_mm=peak(k),
            end_peak_mm=peak(None),
            area_mm2=float(area[-1]),
            fixed_area_mm2=float(fixed[-1]),
            fixed_target_s=at(proj),
            fixed_peak_mm=peak(proj),
            elapsed_s=float(t[-1]),
        )


@dataclass(frozen=True)
class Motion:
    goal: object
    speed: float


def route(wedge, tip, path):
    """Re-open a separate entry before a transverse pass deep in the groove."""
    if abs(tip[0] - path[0][0]) > 0.30:
        a = wedge.slopes[0]
        edge = RADIUS / wedge.normals[0, 2]
        rim = max(a @ q[:2] + edge for q in (tip, *path[:2])) + 1.8
        rim = max(rim, tip[2], path[0][2] + 1.8, path[1][2] + 1.8)
        yield Motion(np.r_[tip[:2], rim], 6.5)
        yield Motion(np.r_[path[0][:2], rim], 5.0)
        rise = max(a @ q[:2] + edge - q[2] for q in path[:2])
        count = max(2, 2 * math.ceil(rise / (2 * SPACING)))
        for k in range(count, 0, -1):
            p, q = path[:2] if k % 2 == 0 else path[1::-1]
            yield Motion(p + [0.0, 0.0, k * SPACING], 1.0)
            yield Motion(q + [0.0, 0.0, k * SPACING], 2.5)
    else:
        p = path[0].copy()
        p[2] = max(p[2] + 0.6, tip[2])
        yield Motion(p, 2.0)
    for i, end in enumerate(path):
        yield Motion(end, 1.0 if i % 2 == 0 else 2.0)


class Timeout(Exception):
    pass


class Trial:
    """Motion for one physical trajectory. Receives one packet each 0.1 s."""

    def __init__(self, world, seed):
        self.world = world
        self.archive = Archive(seed)
        self.watch = Watch()
        self.signal = None
        self.drop = None
        self.retries = 0
        self.shaft_s = None
        self.record = Recorder(world.target_surface)
        self.commands = 0
        self.peak_n = 0.0
        self.at_alert = None
        self.peak_axis_deg = 0.0

    def fork(self):
        # A deep copy includes the plant, stock, rotor, sensor clocks and RNGs.
        return deepcopy(self)

    @property
    def tip(self):
        return self.world.drive.tip - TOP

    def packet(self, cmd):
        w = self.world
        if self.commands >= 950:
            raise Timeout("Total time")
        goal = TOP + cmd.goal
        rpm = w.case.rpm
        p = np.empty((PACKET, 7))
        data = []
        for i in range(PACKET):
            d = goal - w.drive.target
            v = d / max(DT, math.hypot(*d) / cmd.speed)
            work = 0.0
            for j, tick in enumerate(w.intervals(Action(v, rpm))):
                self.retries += int(j != 0)
                s = tick.sample
                work += s.cut.drive_j
                self.peak_n = max(self.peak_n, s.load_n)
                self.peak_axis_deg = max(
                    self.peak_axis_deg,
                    math.degrees(math.acos(min(1.0, -w.drive.axis[2]))),
                )
                data.append((*s.tip_mm, w.grid.elapsed, w.area, w.fixed_area))
                if stem_blocked(w.grid, s.tip_mm, w.drive.axis):
                    self.shaft_s = w.grid.elapsed
                    self._record(data)
                    raise Timeout("Shaft in uncut stock")
            p[i, :3] = self.tip
            p[i, 3:6] = s.force_n
            p[i, 6] = work / DT
        self._record(data)
        self.commands += 1
        return self.archive.read(p)

    def _record(self, data):
        samples = np.asarray(data)
        self.record.append(
            samples[:, :3] - TOP, samples[:, 3], samples[:, 4], samples[:, 5]
        )

    def go(self, cmd, *, branch=None):
        loads = []
        left = math.ceil(10 * (math.dist(self.tip, cmd.goal) / cmd.speed + 3.0))
        while math.dist(self.tip, cmd.goal) > 0.06:
            if not left:
                raise Timeout("Unreachable waypoint")
            p = self.packet(cmd)
            left -= 1
            loads.append(float(np.linalg.norm(p[:, 3:6], axis=1).mean()))
            if branch is not None and self.signal is None:
                self.signal = self.watch.alert(p)
                if self.signal is not None:
                    self.at_alert = self.commands / 10
                    branch(self)
        return loads

    def report(self, reason):
        row = self.record.finish()
        return dict(
            **row,
            reason=reason if self.shaft_s is None else "stem",
            shaft_s=self.shaft_s,
            alarm_s=None if self.signal is None else (self.signal.index + 1) * 0.002,
            packet_s=self.at_alert,
            mean_s=self.drop,
            peak_n=self.peak_n,
            axis_error_deg=self.peak_axis_deg,
            retries=self.retries,
        )


def compare(trial, track, *, trace=None):
    """Fork only when commands would differ. Never consult the score for control."""
    results = {}
    modes = (
        ("flat", "plan", "mean", "alarm", "avoid")
        if track.mode == "flat"
        else (track.mode,)
    )

    def store(r, name, reason):
        results[name] = r.report(reason)
        if trace is not None:
            trace(name, r.record.read())

    def lift(r):
        r.go(Motion(r.tip + [0.0, 0.0, 2.0], 6.5))

    def warned(root):
        if "alarm" in results:
            return
        branch = root.fork()
        try:
            lift(branch)
            store(branch, "alarm", "pair10")
            path = avoid(track.w, branch.signal.center)
            for motion in route(track.w, branch.tip, path):
                branch.go(motion)
            lift(branch)
            store(branch, "avoid", "replanned")
        except Timeout:
            for name in ("alarm", "avoid"):
                if name not in results:
                    store(branch, name, "stalled")

    def stop_at_mean(r, decision):
        try:
            lift(r)
        except Timeout:
            decision = "stalled"
        for name in ("mean", "alarm", "avoid"):
            if name not in results:
                store(r, name, decision)

    def finish_copy(r, name):
        try:
            lift(r)
            store(r, name, "planned")
        except Timeout:
            store(r, name, "stalled")

    def layer(r, y, margin, feed, react):
        r.go(Motion(track.pose(y, margin), 1.0), branch=react)
        return r.go(Motion(track.pose(-y, margin), feed), branch=react)

    root = trial
    y = -1.5
    try:
        react = warned if track.mode == "flat" else None
        for margin in track.passes():
            layer(root, y, margin, 2.5, react)
            y = -y
        if track.mode == "flat":
            # The open-loop reference takes its final 1.35 mm in one pass.
            plan = root.fork()
            try:
                layer(plan, y, -0.60, 2.0, None)
                finish_copy(plan, "plan")
            except Timeout:
                store(plan, "plan", "stalled")
        for margin in FINE + (-1.05,):
            loads = layer(root, y, margin, 2.0, react)
            y = -y
            if (
                track.mode == "flat"
                and "mean" not in results
                and root.watch.faded(loads)
            ):
                root.drop = root.commands / 10.0
                stop_at_mean(root.fork(), "layer_drop")
                react = None
            # Four 0.30 mm cuts from 0.75 mm of planned stock. The remaining
            # layers are for the two resistance-driven comparators only.
            if margin == -0.45:
                finish_copy(root.fork(), track.mode)
            if track.mode in results and (track.mode != "flat" or "mean" in results):
                return results
        stop_at_mean(root, "no_drop")
    except Timeout:
        for name in modes:
            if name not in results:
                store(root, name, "stalled")
    return results
