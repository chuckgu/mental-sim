"""Suction is an independent policy input. The M1 cutting tape stays fixed."""

from dataclasses import dataclass, asdict
from functools import partial
import math
import numpy as np

from .bath import Bath, Resolution
from .cloud import Source
from .wet import Tape
from .cannula import PORTAL, Path
from .visibility import Aperture, OPTICS, SEED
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
    mouth_mm: tuple | None = None


CHOICES = ("none", "beside", "portal", "late")
ACCESS_CHOICES = (*CHOICES, "inside")
DEFAULT_ACCESS = Resolution(
    reflected=True,
    feedback=True,
    hindered_n=4.48,
    outlet_mm=0.65,
    max_extinction_mm2=0.0086,
)


class Inside:
    """Use only observed tip, time, rpm and the actual tube position."""

    def __init__(self):
        self.entry_y = None
        self.aborted = False
        self.start = None
        self.swing = 0.0
        self.last_y = 0.0

    def __call__(self, obs):
        _, y, z = obs.tip_mm
        if self.entry_y is None and not obs.rpm:
            self.entry_y = y
        if self.aborted or obs.rpm or z < RADIUS or self.entry_y - y < 2.9:
            self.start = None
            return policy("portal", obs)
        if self.start is None:
            self.start = obs.time_s
            # Narrow entry ends on the centre line, sweep near an edge.
            self.swing = 1.45 if abs(self.entry_y) > 0.75 else 0.2
            self.last_y = self.swing
        t = obs.time_s - self.start
        if t < 0.2 - 1.0e-8:
            point = (0.0, self.swing, 0.7)
        elif t < 1.8 - 1.0e-8:
            if t < 0.4 - 1.0e-8:
                # Never enter diagonally if access to the top was blocked.
                if (
                    obs.mouth_mm is None
                    or math.dist(obs.mouth_mm[:2], (0.0, self.swing)) > 1.0e-5
                ):
                    self.aborted = True
                    return policy("portal", obs)
            phase = max(0.0, t - 0.3)
            self.last_y = self.swing * math.cos(math.tau * phase / 1.4)
            point = (0.0, self.last_y, -5.0)
        elif t < 2.0 - 1.0e-8:
            point = (0.0, self.last_y, 0.7)
        else:
            return policy("portal", obs)
        return Suction(point, True, 120.0)


def controller(name):
    """Create a fresh controller, with no clock shared between attempts."""
    if name == "inside":
        return Inside()
    if name not in CHOICES:
        raise ValueError("Unknown suction policy")
    return partial(policy, name)


def policy(name, obs):
    if name == "none":
        return Suction()
    if name == "portal":
        return Suction(PORTAL, True, 120.0)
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

    def __init__(self, tape, *, resolution=None, source=None, device=None, tail_s=None):
        if resolution is None:
            resolution = DEFAULT_ACCESS if tape.access else Resolution()
        self.bath = b = Bath(tape, resolution=resolution, source=source, device=device)
        self.motion = Path(b) if tape.access else None
        if tape.access:
            prefix = b.source.end(b.seconds[tape.wash_tick])
            # Paired controls use the same subset. Between clock phases
            # redraw the diagnostic half without changing physical transport.
            k = (resolution.offset_s or 0.0) / resolution.coupling_s
            # Interleave an optional second set of observation clocks.
            # Preserve the original seeds at all integer phases.
            key = round(k)
            if math.isclose(k % 1, 0.5, abs_tol=1.0e-9):
                key = math.ceil(resolution.flow_s / resolution.coupling_s) + math.floor(
                    k
                )
            self.half_seed = SEED + key
            self.meter = Aperture(b.cloud, prefix=prefix, seed=self.half_seed)
        else:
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
        return self.bath.elapsed_us == self.until or (
            self.motion is not None and self.motion.failed
        )

    def observe(self):
        b = self.bath
        p, rpm = b.rotor()
        if self.motion is not None and self.motion.failed:
            p = self.motion.tool.impact_tip
        load = float(b.tape.trial.samples["load_n"][b.tick() - 1]) if b.tick() else 0.0
        return Observation(
            b.time_s,
            tuple(map(float, p)),
            rpm,
            load,
            self.transmission,
            float(b.flux_ml[2]),
            self.action,
            self.motion.mouth if self.motion is not None else self.action.mouth_mm,
        )

    def step(self, action):
        if self.done or not isinstance(action, Suction):
            raise ValueError("Expected a policy command in a running trial")
        b = self.bath
        stop = min(self.until, b.elapsed_us + 100_000)
        # Cut exactly at the transition to the post-drive hold for replay.
        if b.elapsed_us < b.total < stop:
            stop = b.total
        if self.motion is None:
            last = int(np.searchsorted(b.times, stop, side="right") - 1)
            check_clearance(b.tape, b.tick(), last, action.mouth_mm)
        dt = (stop - b.elapsed_us) * 1.0e-6
        b.advance(
            stop * 1.0e-6,
            mouth=action.mouth_mm,
            suction=action.flow,
            motion=self.motion,
        )
        if self.motion is not None:
            self.on_s = self.motion.active_s
        elif action.flow:
            self.on_s += dt
        self.action = action
        self.tau = self.meter.observe()
        self.transmission = clarity(self.tau)
        return self.observe()


def evaluate(
    tape,
    decide,
    *,
    resolution=None,
    source=None,
    device=None,
    capture=False,
    verify=False,
    tail_s=None,
    progress=None,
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
    # The observed timeline includes t=0 and splits at the tape boundary.
    count = (
        1 + (b.total + 99_999) // 100_000 + (sim.until - b.total + 99_999) // 100_000
    )
    frames = []
    digest = hashlib.sha256()

    def collect():
        p = b.state()
        trace.append(_measurement(sim, p))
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
            if sim.motion is not None:
                digest.update(sim.meter.cover_tau.tobytes())
                digest.update(sim.meter.half_tau.tobytes())
                digest.update(repr(sim.motion.mouth).encode())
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

        if progress is not None:
            progress(len(trace), count)

    obs = sim.observe()
    collect()
    while not sim.done:
        action = decide(obs)
        obs = sim.step(action)
        collect()
    trace[0]["action"] = trace[1]["action"]
    summary = _summary(sim, trace, perf_counter() - start)
    if verify:
        summary["trace_digest"] = digest.hexdigest()
    return Run(tape, b.source, summary, trace, frames)


def _measurement(sim, p):
    b = sim.bath
    tape = b.tape
    a, c = p.balance(b.source)
    if max(a.relative, c.relative) > 1.0e-6:
        raise RuntimeError("Packet budget exceeded")
    row = dict(
        time_s=b.time_s,
        tick=b.tick(),
        action=asdict(sim.action),
        water_ml=b.flux_ml.tolist(),
        mineral_mm3=asdict(a),
        marrow_mm3=asdict(c),
        transmission=sim.transmission,
    )
    if tape.wash_tick is None:
        return row
    access = sim.motion
    if access is not None:
        tube = access.tool
        mineral, marrow = sim.meter.roof_volumes(p)
        row.update(
            roof_mm3=mineral + marrow,
            roof_mineral_mm3=mineral,
            roof_marrow_mm3=marrow,
            mouth_mm=access.mouth,
            contacts=tube.contacts if tube else 0,
            contact_s=tube.contact_s if tube else 0.0,
            blocked=bool(tube and tube.blocked is not None),
            failed=access.failed,
            suction_ml_min=b.last.suction if b.last else 0.0,
            half_transmission=clarity(sim.meter.half_tau),
            # Diagnostics only. Neither bracket is passed into the controller.
            transmission_q1=clarity(0.5 * sim.tau),
            half_transmission_q1=clarity(0.5 * sim.meter.half_tau),
        )
        for key in ("floor_haze", "floor_cover", "floor_visible", "floor_visible_q1"):
            row[key] = row["half_" + key] = None
    geom = visible = None
    if b.tick() >= tape.wash_tick:
        bone = tape.trial.world.case.lamina
        depth = bone.thickness - bone.shell
        rays, geom, visible = sim.meter.floor(sim.tau, depth)
        if access is not None:
            for prefix, half in (("", False), ("half_", True)):
                detail = sim.meter.floor_detail(sim.tau, depth, half=half)
                for name in ("haze", "cover", "visible", "visible_q1"):
                    row[prefix + "floor_" + name] = getattr(detail, name)
        row["floor_rays"] = rays
    row.update(floor_open=geom, floor_transmission=visible)
    return row


def _summary(sim, trace, wall_s):
    b = sim.bath
    tape = b.tape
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
        wall_s=wall_s,
    )
    if tape.wash_tick is not None:
        summary.update(
            _floor_summary(tape, trace, trace[-1].get("floor_rays", 0), off, rt)
        )
    if sim.motion is not None:
        summary.update(_access_summary(sim, trace, summary, t))
    return summary


def _access_summary(sim, trace, base, t):
    half = np.array([r["half_transmission"] for r in trace])
    mean_half = float(np.trapezoid(half, t) / t[-1])
    motion = sim.motion
    tube = motion.tool
    out = dict(
        tool_collision=motion.failed,
        failure="tool_collision" if motion.failed else None,
        failure_s=tube.failure_s if tube else None,
        impact_tip_mm=tube.impact_tip if tube else None,
        contacts=trace[-1]["contacts"],
        first_contact_s=tube.first_contact_s if tube else None,
        last_contact=tube.cause if tube else None,
        contact_s=trace[-1]["contact_s"],
        mouth_mm=motion.mouth,
        travel_mm=tube.distance_mm if tube else 0.0,
        occluded_s=motion.occluded_s,
        optics=OPTICS,
        roof_z_mm=round(sim.meter.roof_z, 6),
        roof_mm3=trace[-1]["roof_mm3"],
        roof_mineral_mm3=trace[-1]["roof_mineral_mm3"],
        roof_marrow_mm3=trace[-1]["roof_marrow_mm3"],
        max_roof_mm3=max(r["roof_mm3"] for r in trace),
        optical_width_mm=sim.meter.width,
        half_mean_transmission=mean_half,
        half_end_transmission=float(half[-1]),
        half_recovery_s=None,
        half_after_clear_s=None,
    )
    for key in ("floor_haze", "floor_cover", "floor_visible", "floor_visible_q1"):
        out["end_" + key] = trace[-1][key]
        out["half_end_" + key] = trace[-1]["half_" + key]
    d = abs(base["mean_transmission"] - mean_half)
    if base["floor_rays"]:
        d = max(d, abs(out["end_floor_visible"] - out["half_end_floor_visible"]))
    out["half_difference_pp"] = d * 100
    out["half_seed"] = sim.half_seed
    if motion.failed:
        # No future state, successful restoration or credited task completion
        # may be inferred from the mechanically precomputed tape.
        for key in ("through_s", "cleared_s", "off_s", "wash_start_s"):
            if base[key] is not None and base[key] > t[-1]:
                out[key] = None
        out.update(censored=True, recovery_s=None, after_clear_s=None)
    elif base["floor_rays"] and base["cleared_s"] is not None:
        cleared = base["cleared_s"]
        delay = recovery(t, (r["half_floor_visible"] for r in trace), cleared)
        out["half_after_clear_s"] = delay
        if delay is not None:
            out["half_recovery_s"] = cleared - base["off_s"] + delay
    for prefix in ("", "half_"):
        v = [r[prefix + "transmission_q1"] for r in trace]
        out[prefix + "mean_transmission_q1"] = float(np.trapezoid(v, t) / t[-1])
        out[prefix + "end_transmission_q1"] = v[-1]
        clear = base["cleared_s"]
        delay = None
        if not motion.failed and base["floor_rays"] and clear is not None:
            delay = recovery(t, (r[prefix + "floor_visible_q1"] for r in trace), clear)
        out[prefix + "after_clear_s_q1"] = delay
        out[prefix + "recovery_s_q1"] = (
            None if delay is None else clear - base["off_s"] + delay
        )
    out["censored_q1"] = out["recovery_s_q1"] is None
    return out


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
            (
                r["floor_visible"] if "floor_visible" in r else r["floor_transmission"]
                for r in trace
            ),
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
