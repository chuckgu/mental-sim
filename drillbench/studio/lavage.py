"""Suction is an independent policy input. The M1 cutting tape stays fixed."""

from dataclasses import dataclass, asdict
import numpy as np

from .bath import Bath, Resolution
from .cloud import Source
from .wet import Tape
from .current import OUTER, SHAFT
from .lamina import RADIUS, TOP
from .saline import IRRIGATION
from .turbidity import Meter, clarity


@dataclass(frozen=True, slots=True)
class Suction:
    mouth_mm: tuple | None = None
    on: bool = False
    strength_ml_min: float = 0.0

    def __post_init__(self):
        p = self.mouth_mm
        if (
            type(self.on) is not bool
            or type(self.strength_ml_min) not in (int, float)
            or not 0.0 <= self.strength_ml_min <= IRRIGATION
            or (self.on and p is None)
        ):
            raise ValueError("Invalid sink setting")
        if p is not None and (
            not isinstance(p, tuple)
            or len(p) != 3
            or not all(-7.0 <= x <= 7.0 for x in p)
        ):
            raise ValueError("Outside the submerged fixture")

    @property
    def flow(self):
        return self.strength_ml_min if self.on else 0.0


@dataclass(frozen=True, slots=True)
class Observation:
    time_s: float
    tip_mm: tuple
    rpm: float
    load_n: float
    transmission: float
    aspirated_ml: float
    previous: Suction


CHOICES = ("none", "beside", "portal", "late")


def policy(name, obs):
    if name == "none":
        return Suction()
    if name == "portal":
        return Suction((5.6, 1.5, 3.4), True, 120.0)
    if name in ("beside", "late"):
        return Suction(
            (3.0, float(obs.tip_mm[1]), 0.8), name == "beside" or obs.rpm == 0.0, 120.0
        )
    raise ValueError("Unknown suction policy")


def recovery(times, transmission, off):
    """First 300 ms interval at or above 90% after shutoff. None if censored."""
    start = None
    for t, v in zip(times, transmission, strict=True):
        if t < off - 1.0e-8:
            continue
        if v < 0.90:
            start = None
        elif start is None:
            start = t
        elif t >= start + 0.30 - 1.0e-8:
            return max(0.0, float(start - off))
    return None


@dataclass(slots=True)
class Snapshot:
    ids: np.ndarray
    xyz: np.ndarray
    status: np.ndarray
    tau: np.ndarray
    arrivals: np.ndarray


@dataclass(slots=True)
class Run:
    tape: Tape
    source: Source
    summary: dict
    trace: list
    frames: list


def check_clearance(tape, first, last, mouth):
    """Reject a static cannula crossing the remaining stock, burr or shaft."""
    if mouth is None:
        return
    point = np.asarray(mouth)
    tr = tape.trial
    tips = tr.samples["tip_mm"][max(0, first - 1) : max(1, last)] - TOP
    r = np.linalg.norm(tips[:, :2] - point[:2], axis=1) - OUTER
    if np.any(r < SHAFT) or np.any(
        r * r + np.maximum(0.0, point[2] - tips[:, 2]) ** 2 < RADIUS**2
    ):
        raise ValueError("Cannula intersects the tool")
    if point[2] < 0.0:
        g = tr.world.grid
        x, y, z = (a - o - c for a, o, c in zip(g.axes, TOP, point))
        dx = np.maximum(abs(x) - g.h * 0.5, 0.0)
        dy = np.maximum(abs(y) - g.h * 0.5, 0.0)
        under = (dx[:, None] ** 2 + dy**2) < OUTER**2
        solid = tape.solid(first, fluid=True)
        if np.any(solid[under][:, z > -0.5 * g.h]):
            raise ValueError("Cannula intersects stock")


class Lavage:
    """Observe, choose a command and advance by one policy interval."""

    def __init__(
        self, tape, *, resolution=Resolution(), source=None, device=None, tail_s=None
    ):
        self.bath = b = Bath(tape, resolution=resolution, source=source, device=device)
        self.meter = Meter(b.cloud)
        self.action = Suction()
        self.tau = self.meter.observe()
        self.transmission = 1.0
        if tail_s is None:
            tail_s = 4.0 if tape.wash_tick is None else 0.0
        self.until = round(tail_s * 1.0e6) + b.total
        if not b.total <= self.until <= b.total + 60_000_000:
            raise ValueError("Invalid clearance period")
        self.on_s = 0.0

    @property
    def done(self):
        return self.bath.elapsed_us == self.until

    def observe(self):
        b = self.bath
        p, rpm = b.rotor()
        load = float(b.tape.trial.samples["load_n"][b.tick() - 1]) if b.tick() else 0.0
        return Observation(
            b.time_s,
            tuple(map(float, p)),
            rpm,
            load,
            self.transmission,
            float(b.flux_ml[2]),
            self.action,
        )

    def step(self, action):
        if self.done or not isinstance(action, Suction):
            raise ValueError("Expected a policy command in a running trial")
        b = self.bath
        stop = min(self.until, b.elapsed_us + 100_000)
        # Cut exactly at the transition to the post-drive hold for replay.
        if b.elapsed_us < b.total < stop:
            stop = b.total
        last = int(np.searchsorted(b.times, stop, side="right") - 1)
        check_clearance(b.tape, b.tick(), last, action.mouth_mm)
        dt = (stop - b.elapsed_us) * 1.0e-6
        b.advance(stop * 1.0e-6, mouth=action.mouth_mm, suction=action.flow)
        if action.flow:
            self.on_s += dt
        self.action = action
        self.tau = self.meter.observe()
        self.transmission = clarity(self.tau)
        return self.observe()


def evaluate(
    tape,
    decide,
    *,
    resolution=Resolution(),
    source=None,
    device=None,
    capture=False,
    verify=False,
    tail_s=None,
):
    """One causal suction policy. Every decision sees only the preceding frame."""
    import hashlib
    from time import perf_counter
    from .cloud import ASPIRATED

    start = perf_counter()
    sim = Lavage(
        tape, resolution=resolution, source=source, device=device, tail_s=tail_s
    )
    b = sim.bath
    if capture:
        b.cloud.record_arrivals()
    trace = []
    frames = []
    digest = hashlib.sha256()

    floor_rays = 0

    def collect():
        nonlocal floor_rays
        p = b.state()
        a, c = p.balance(b.source)
        if max(a.relative, c.relative) > 1.0e-6:
            raise RuntimeError("Packet budget exceeded")
        trace.append(
            dict(
                time_s=b.time_s,
                tick=b.tick(),
                action=asdict(sim.action),
                water_ml=b.flux_ml.tolist(),
                mineral_mm3=asdict(a),
                marrow_mm3=asdict(c),
                transmission=sim.transmission,
            )
        )
        if tape.wash_tick is not None:
            geom = visible = None
            if b.tick() >= tape.wash_tick:
                bone = tape.trial.world.case.lamina
                floor_rays, geom, visible = sim.meter.floor(
                    sim.tau, bone.thickness - bone.shell
                )
            trace[-1].update(floor_open=geom, floor_transmission=visible)
        if verify:
            for data in (
                p.position_mm,
                p.status,
                p.changed_us,
                b.cloud.velocity.numpy()[: b.cloud.end],
                b.fluid.face.numpy(),
                sim.tau,
                b.flux_ml,
            ):
                digest.update(np.ascontiguousarray(data))
        if capture:
            # Includes all active material and the last policy interval's sink arrivals.
            select = (p.status < ASPIRATED) | (
                (p.status == ASPIRATED) & (p.changed_us > b.elapsed_us - 100_000)
            )
            idx = np.flatnonzero(select).astype(np.int32)
            frames.append(
                Snapshot(
                    idx,
                    p.position_mm[idx],
                    p.status[idx].astype("u1"),
                    sim.tau,
                    b.cloud.arrivals(idx[p.status[idx] == ASPIRATED]),
                )
            )

    obs = sim.observe()
    collect()
    while not sim.done:
        action = decide(obs)
        obs = sim.step(action)
        collect()
    trace[0]["action"] = trace[1]["action"]
    summary = b.report()
    samples = tape.trial.samples
    ended = np.flatnonzero((samples["next_rpm"] == 0.0) & (samples["phase"] == "stop"))
    if len(ended) == 0:
        raise ValueError("Expected an observed drive shutoff")
    off = float(samples["time_s"][ended[0]])
    t = np.array([r["time_s"] for r in trace])
    v = np.array([r["transmission"] for r in trace])
    rt = recovery(t, v, off)
    summary.update(
        off_s=off,
        active_s=sim.on_s,
        recovery_s=rt,
        censored=rt is None,
        min_transmission=float(v.min()),
        end_transmission=float(v[-1]),
        mean_transmission=float(np.trapezoid(v, t) / t[-1]),
        exposure_loss_s=float(np.trapezoid(1.0 - v, t)),
        grid_mm=tape.trial.world.grid.h,
        through_s=tape.trial.summary["through_s"],
        device=str(b.fluid.device),
        wall_s=perf_counter() - start,
    )
    if tape.wash_tick is not None:
        summary.update(_floor_summary(tape, trace, floor_rays, off, rt))
    if verify:
        summary["trace_digest"] = digest.hexdigest()
    return Run(tape, b.source, summary, trace, frames)


def _floor_summary(tape, trace, n, off, optical):
    s = tape.trial.samples
    k = tape.wash_tick
    # Require that the entire sphere has left and remains outside the slot.
    # Use the actual servo position at every accepted substep.
    inside = np.flatnonzero(s["tip_mm"][k - 1 :, 2] - TOP[2] < RADIUS)
    i = k - 1 + (int(inside[-1]) + 1 if len(inside) else 0)
    cleared = float(s["time_s"][i]) if i < len(s) else None
    elapsed = None
    if n and cleared is not None:
        elapsed = recovery(
            (r["time_s"] for r in trace),
            (r["floor_transmission"] for r in trace),
            cleared,
        )
    rt = None if elapsed is None else cleared - off + elapsed
    return dict(
        withdraw=tape.withdraw,
        wash_start_s=float(s["time_s"][k - 1]),
        cleared_s=cleared,
        floor_rays=n,
        end_floor_open=trace[-1]["floor_open"],
        end_floor_transmission=trace[-1]["floor_transmission"],
        optical_recovery_s=optical,
        recovery_s=rt,
        after_clear_s=elapsed,
        censored=rt is None,
    )
