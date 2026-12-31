"""Mechanics of the first loss of resistance on public practice specimens.

The reference approach and thinning sequences are unchanged. This study
deliberately runs without the image-dependent decisions, fluid or tissue force.
Only the referee sees true depth, breakthrough or support displacement.
"""

import math
from dataclasses import dataclass, asdict
from types import SimpleNamespace

import numpy as np

from drillbench.studio.breath import Breath, Coupled, Marker, Support
from drillbench.studio.branch import Moment
from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.laminotomies import version
from drillbench.studio.laminotomy import PLAN, Report
from drillbench.studio.laminotomy_two import TASK
from drillbench.studio.live import Machine
from drillbench.studio.sweep import Action
from .laminotomy_limits import Bare
from .laminotomy_outside import practice
from .laminotomy_policy import Careful, LIMITS, RULES

CASES = ("p01.2", "p03.2", "p05.2", "p08.2")
SIZES = (0.0, 0.65, 1.1, 1.5)
DELAYS = (0.0, 0.1, 0.2, 0.3)
K = (5.0, 9.27)
GROUPS = ("primary", "tracking", "grid", "interval", "marker_grid")
SENSOR = np.dtype(
    [
        ("time_s", "f8"),
        ("tip_mm", "f8", 3),
        ("force_n", "f8", 3),
        ("rpm", "f8"),
        ("power_w", "f8"),
    ]
)


def practice_cases():
    return dict(practice(TASK))


@dataclass(frozen=True, slots=True)
class Job:
    case: str
    size: float = 0.0
    phase: int = 0
    k: float | None = None
    delay: float | None = None
    predict: bool = False
    grid: int = 3
    dt: float = 0.002

    def __post_init__(self):
        if (
            self.case not in CASES
            or self.size not in SIZES
            or self.phase not in range(8)
            or (not self.size and self.phase)
        ):
            raise ValueError("Expected a practice specimen, excursion and phase")
        if (
            self.k not in (None, *K)
            or self.delay not in (None, *DELAYS)
            or (self.delay is None and self.predict)
        ):
            raise ValueError("Invalid support or marker")
        if self.grid not in (3, 6) or self.dt not in (0.002, 0.001):
            raise ValueError("Invalid resolution")


def design(group):
    if group not in GROUPS:
        raise ValueError("Unknown study group")
    for size in SIZES:
        for phase in range(8 if size else 1):
            for case in CASES:
                if group == "primary":
                    for k in (None, *K):
                        yield Job(case, size, phase, k)
                elif group == "tracking":
                    for k in K:
                        for delay in DELAYS:
                            for predict in (False, True):
                                yield Job(case, size, phase, k, delay, predict)
                elif group == "marker_grid":
                    # Separately check how contact resolution affects even a
                    # marker with no transport latency at the central excursion.
                    if size == 1.1:
                        for k in K:
                            yield Job(case, size, phase, k, 0.0, False, grid=6)
                # Pair resolution checks on all phases at the central excursion
                # and at rest. Keep the reference 500 Hz controller observations.
                elif size in (0.0, 1.1):
                    for k in K:
                        yield Job(
                            case,
                            size,
                            phase,
                            k,
                            grid=6 if group == "grid" else 3,
                            dt=0.001 if group == "interval" else 0.002,
                        )


class Gate(Careful):
    """Stop before looking into the groove, when thinning first signals open."""

    def __init__(self):
        super().__init__([rule for rule in RULES if rule != "touch"], LIMITS[TASK])

    def steps(self):
        yield from self.touch_off()
        yield from self.start()
        yield from self.bulk()
        yield from self.thin(self.limits.open)
        yield Report("opened")


def approach(target, point, speed, dt, rpm):
    v = (0.0, 0.0, 0.0)
    if point is not None and speed:
        d = point - target
        distance = math.hypot(*d)
        if distance > 1.0e-9:
            v = tuple(d / max(dt, distance / speed))
    return Action(v, rpm)


def follow(target, point, speed, dt, rpm, taken, shift):
    """Traverse the registered path and translate its frame independently.

    Return the part of commanded z velocity due to frame motion. The global
    speed cap scales both components. The governor subsequently scales both
    by the factor of each accepted substep.
    """
    path_target = target.copy()
    path_target[2] -= taken
    feed = approach(path_target, point, speed, dt, rpm)
    motion = max(-5.0, min(5.0, (shift - taken) / dt))
    x, y, z = feed.velocity_mm_s
    z += motion
    scale = 7.0 / max(7.0, math.hypot(x, y, z))
    return Action((x * scale, y * scale, z * scale), rpm), motion * scale


class ArmRun(Bare):
    """Bare's encoder, noise and truth checks with a moving support."""

    def __init__(self, job):
        case = practice_cases()[job.case]
        if job.grid == 3 and job.dt == 0.002:
            super().__init__(case)
        else:
            self._case = case
            self._shift = np.array([0.0, 0.0, case.rise_mm])
            self.machine = Machine(
                version(case)._specimen(case),
                h=1 / job.grid,
                dt=job.dt,
                start_mm=np.array(PLAN.start_mm) - self._shift,
                rpm=0.0,
            )
            self.entry = SimpleNamespace(bath=SimpleNamespace(elapsed_us=0))
        wave = Breath(job.size, job.phase / 8)
        self.marker = Marker(wave, job.delay, job.predict)
        self.system = Coupled(
            self.machine.world, wave, Support(job.k) if job.k else None
        )
        self.job = job
        self.peak = 0.0
        self.peak_depth = -math.inf
        self.max_time = None
        self.max_push = 0.0
        self.time_with_limited_joints = 0.0
        self.spring_error = self.work = self.defect = self.max_overlap = (
            self.max_balance
        ) = 0.0
        self.taken = 0.0
        self.max_follow_error = 0.0
        self.max_marker = 0.0
        self.before = 0.0
        self.at_open = None
        self.tail = []
        self.replay = [] if (job.k and not job.size and job.delay is None) else None
        self.checkpoint = None
        self.signal_times = [None, None]

    def observe(self):
        o = super().observe()
        if self.job.delay is not None:
            # World position is known to the encoder. Only the measured
            # marker displacement is subtracted for the policy.
            arm = o.arm.copy()
            # Each encoder sample belongs to a different camera history. In
            # particular, locating first contact must not borrow the marker
            # reading at the end of this 100 ms observation.
            for i in range(len(arm)):
                stamp = max(0.0, o.time_s - 0.002 * (len(arm) - 1 - i))
                arm[i, 2] -= self.marker.read(stamp)
            arm.flags.writeable = False
            o.arm = arm
            o.tip_mm = tuple(map(float, arm[-1, :3]))
        return o

    def _referee(self, r):
        s = r.tick.sample
        t = s.cut.time_s
        depth = TOP[2] + RADIUS - s.tip_mm[2] - self._case.thickness_mm
        if depth > self.peak_depth:
            self.peak_depth = float(depth)
            self.max_time = t
        self.max_push = max(self.max_push, -r.yielded_mm)
        if self.system.robot.joint_limited:
            self.time_with_limited_joints += s.cut.dt_s
        self.peak = max(self.peak, s.load_n)
        self.max_overlap = max(self.max_overlap, s.overlap_mm)
        self.max_balance = max(self.max_balance, s.balance_n)
        self.spring_error = max(self.spring_error, abs(r.spring_residual_nmm))
        self.defect += abs(r.work_residual_nmm)
        self.work += abs(r.breath_work_nmm) + abs(r.command_work_nmm)
        for i, gap in enumerate((0.6, 1.6)):
            if self.signal_times[i] is None and depth >= gap:
                self.signal_times[i] = t
        if self.at_open is None and self.machine.world.through is not None:
            self.at_open = t
        if self.at_open is None:
            self.before = r.yielded_mm
        if self.at_open is not None and t <= self.at_open + 0.1 + 1.0e-9:
            self.tail.append(
                (t, float(depth), r.yielded_mm, float(self.system.lab_target[2]))
            )
        if self.replay is not None and (
            self.at_open is None or t <= self.at_open + 0.1 + 1.0e-9
        ):
            self.replay.append((r.tick.action, s.cut.dt_s, float(depth)))

    def step(self, motion, *, on_release=False):
        world = self.machine.world
        bath = self.entry.bath
        aim = self.aim(motion)
        goal = None if aim.target_mm is None else np.asarray(aim.target_mm) + TOP
        end = bath.elapsed_us + 100000
        if self.replay is not None and self.at_open is None:
            # Save actual stock, arm, support and time. A second run from
            # registration may take a different substep at a grazing contact.
            self.checkpoint = Moment(self.system)
            self.replay.clear()
        rows = []
        while self.machine.elapsed_us < end:
            now = world.grid.elapsed
            shift = self.marker.read(now)
            self.max_marker = max(self.max_marker, abs(self.system.b - shift))
            if self.job.delay is None:
                action = approach(
                    self.system.lab_target, goal, aim.speed_mm_s, world.dt, aim.rpm
                )
                transport = 0.0
            else:
                action, transport = follow(
                    self.system.lab_target,
                    goal,
                    aim.speed_mm_s,
                    world.dt,
                    aim.rpm,
                    self.taken,
                    shift,
                )
            for r in self.system.intervals(action):
                self.machine.openings.add(world, r.tick)
                s = r.tick.sample
                t = s.cut.time_s
                self.taken += transport * r.tick.factor * s.cut.dt_s
                self.max_follow_error = max(
                    self.max_follow_error, abs(r.bone_mm - self.taken)
                )
                self.marker.record(t, r.bone_mm)
                rows.append(
                    (t, r.lab_tip, s.force_n, s.cut.rpm, s.cut.drive_j / s.cut.dt_s)
                )
                self._referee(r)
                if on_release and self.at_open is not None:
                    # Referee-only branch. Do not finish a partially executed
                    # command and do not return a privileged observation.
                    return None
        bath.elapsed_us = end
        self.machine.tape.trial.samples = np.array(rows, dtype=SENSOR)
        return self.observe()

    def record(self, policy, end):
        return dict(
            job=asdict(self.job),
            outcome=end,
            time_s=self.entry.bath.elapsed_us / 1.0e6,
            first_s=self.at_open,
            opened_mm2=self.opened_mm2,
            deepest_mm=self.peak_depth,
            max_time_s=self.max_time,
            max_push_mm=self.max_push,
            limited_s=self.time_with_limited_joints,
            declaration_mm=float(
                TOP[2]
                + RADIUS
                - self.machine.world.drive.tip[2]
                - self._case.thickness_mm
            ),
            gaps_s=self.signal_times,
            peak_n=self.peak,
            surface_error_mm=policy.surface - self._case.rise_mm,
            worst_read_error_mm=self.max_marker,
            balance_n=self.max_balance,
            overlap_mm=self.max_overlap,
            support_error_nmm=self.spring_error,
            l1_error_nmm=self.defect,
            work_nmm=self.work,
            retries=self.system.retries,
            return_mm=max([0.0, *(z - self.before for _, _, z, _ in self.tail)])
            if self.tail
            else None,
            after_s=(self.tail[-1][0] - self.at_open) if self.tail else None,
        )


def tail(system, thickness, lift, seconds):
    """One breath after a declaration. No further marker corrections.

    Hold fixes the lab command and locks the motor. Lift follows the reference
    withdrawal's turning first 1.5 mm, and raises the target a total of 2 mm.
    """
    w = system.world
    start = w.grid.elapsed
    p0 = system.robot.robot.position
    target = p0.copy()
    target[2] += 2.0
    peak = stopped = -math.inf
    held = events = 0.0
    after_stop_force = 0.0
    force_time = None
    lost_time = 0.0
    maximum = 0.0
    when = None
    while w.grid.elapsed - start < seconds - 1.0e-8:
        if lift:
            rotate = system.lab_target[2] < p0[2] + 1.5
            action = approach(
                system.lab_target, target, 6.5, w.dt, PLAN.rpm if rotate else 0.0
            )
        else:
            action = Action((0.0, 0.0, 0.0), 0.0)
        for row in system.intervals(action):
            s = row.tick.sample
            depth = TOP[2] + RADIUS - s.tip_mm[2] - thickness
            peak = max(peak, float(depth))
            maximum = max(maximum, s.load_n)
            if depth >= 0.6 and when is None:
                when = w.grid.elapsed - start
            if not action.rpm:
                held += s.cut.dt_s
                if s.load_n > events:
                    events = s.load_n
                    force_time = w.grid.elapsed - start
                if held > 0.1:
                    after_stop_force = max(after_stop_force, s.load_n)
            if row.tick.joint_limited:
                lost_time += s.cut.dt_s
            if not action.rpm:
                stopped = max(stopped, float(depth))
    return dict(
        peak_mm=peak,
        peak_n=maximum,
        stopped_mm=stopped if held else None,
        stopped_n=events if held else None,
        peak_time_s=force_time,
        limited_s=lost_time,
        after_settling_n=after_stop_force if held > 0.1 else None,
        stopped_s=held,
        first_dura_s=when,
        raised_mm=float(system.robot.robot.position[2] - p0[2]),
    )


def tails(system, thickness, *, seconds=5.0):
    from_state = Moment(system)
    result = {}
    for key in ("hold", "lift"):
        try:
            result[key] = tail(system, thickness, key == "lift", seconds)
        finally:
            from_state.back()
    return result


@dataclass(frozen=True)
class _Fixed:
    at: float

    def displacement(self, t):
        return self.at


def no_recoil(run):
    """Replay identical commands but arrest the loaded vertebra just before breakthrough.

    This is a causal ablation for analysis only. The policy never learns this instant.
    """
    m = run.system
    run.checkpoint.back()
    retries = m.retries
    t0 = run.at_open
    changes = []
    peak_target = 0.0
    for cmd, dt, depth in run.replay:
        t = m.world.grid.elapsed + dt
        if t >= t0 - 1.0e-9 and m.support is not None:
            m.breath = _Fixed(m.b)
            m.support = None
        # Same force tolerance and substepping as the measured trajectory.
        # Arresting the support can require a different number of substeps.
        # Compare only at the original observation instants.
        row = tuple(m.intervals(cmd, dt))[-1]
        if abs(m.world.grid.elapsed - t) > 1.0e-9:
            raise AssertionError("Different clock in arrested-support replay")
        other = TOP[2] + RADIUS - row.tick.sample.tip_mm[2] - run._case.thickness_mm
        if t < t0 - 1.0e-9:
            if abs(depth - other) > 1.0e-9:
                raise AssertionError("Different approach before intervention")
        else:
            peak_target = max(
                peak_target, abs(run.tail[len(changes)][3] - m.lab_target[2])
            )
            changes.append((float(depth - other), float(other), t - t0))
    best = max(changes)
    return dict(
        max_added_mm=best[0],
        at_s=best[2],
        extra_peak_mm=max(r[1] for r in run.tail) - max(x[1] for x in changes),
        command_z_difference_mm=float(peak_target),
        retries=m.retries - retries,
    )


def withdraw(system, thickness, mm, turn, seconds, *, step_us=None):
    """Move to a higher laboratory target. Physical clearance is only scored.

    Continue the command if the tip catches. On reaching the reference policy's
    0.06 mm target tolerance, switch the rotating variant off permanently.
    """
    w = system.world
    start = w.grid.elapsed
    p = system.robot.robot.position
    target = p.copy()
    target[2] += mm
    arrival = exited = reentry = settled_peak = None
    peak = stopped = 0.0
    on = off = removed = 0.0
    dt = w.dt if step_us is None else step_us / 1e6
    work = overlap = balance = speed = 0.0
    steps = 0
    depth = -math.inf
    while w.grid.elapsed - start < seconds - 1e-8:
        rpm = PLAN.rpm if turn and arrival is None else 0.0
        cmd = approach(system.lab_target, target, 6.5, dt, rpm)
        for step in system.intervals(cmd, dt):
            s = step.tick.sample
            if step_us is not None:
                steps += 1
                work += step.relative_work_nmm
                overlap = max(overlap, s.overlap_mm)
                balance = max(balance, s.balance_n)
                speed = max(speed, abs(step.velocity_mm_s))
            t = w.grid.elapsed - start
            clearance = float(s.tip_mm[2] - TOP[2] - RADIUS)
            depth = max(depth, -clearance - thickness)
            removed += s.cut.removed_mm3
            peak = max(peak, s.load_n)
            if s.cut.rpm > 0:
                on += s.cut.dt_s
            else:
                stopped = max(stopped, s.load_n)
                off += s.cut.dt_s
            if arrival is None and math.dist(step.lab_tip, target) <= 0.06:
                arrival = t
            if arrival is not None and t >= arrival + 0.1:
                settled_peak = max(settled_peak or 0.0, s.load_n)
            if clearance >= 0 and exited is None:
                exited = t
            if clearance < 0 and exited is not None and reentry is None:
                reentry = t
    r = dict(
        goal_mm=mm,
        raised_mm=float(system.robot.robot.position[2] - p[2]),
        peak_mm=depth,
        peak_n=peak,
        stopped_n=stopped if off else None,
        settled_n=settled_peak,
        arrival_s=arrival,
        exit_s=exited,
        reentry_s=reentry,
        end_clearance_mm=clearance,
        on_s=on,
        removed_mm3=removed,
    )
    if step_us is not None:
        r.update(
            duration_s=w.grid.elapsed - start,
            accepted_steps=steps,
            work_nmm=work,
            overlap_mm=overlap,
            balance_n=balance,
            support_speed_mm_s=speed,
        )
    return r


def withdrawals(
    run, surface, lab_z, *, seconds=5.0, step_us=None, only_out_still=False
):
    # Target only the registered height from touch-off. No actual respiratory
    # phase, latent height or breakthrough depth is available to the command.
    out_mm = surface + PLAN.radius_mm + 1.2 - lab_z
    if out_mm <= 0:
        raise ValueError("Outside goal must be above the burr")
    state = Moment(run.system)
    result = {}
    for place, distance in (("near", 2.0), ("out", out_mm)):
        for motor, turn in (("still", False), ("turn", True)):
            if only_out_still and (place != "out" or turn):
                continue
            try:
                result[f"{place}_{motor}"] = withdraw(
                    run.system,
                    run._case.thickness_mm,
                    distance,
                    turn,
                    seconds,
                    step_us=step_us,
                )
            finally:
                state.back()
    return result


# Diagnostic only. This particular stopped withdrawal reversed direction
# and crossed both reference depths at 2 ms. Do not replace its original row.
STEP_AUDIT = Job("p05.2", 1.1, 3, 5.0)


def withdrawal_steps(run, surface, lab_z, *, seconds=5.0):
    """Refine the withdrawal clock independently of the approach.

    Retain work for the 2 ms stopped retreat and check that its trajectory
    matches the original. Repeat all four actions at both finer resolutions.
    """
    intervals = (2000, 1000, 500, 250) if run.job == STEP_AUDIT else (2000, 1000, 500)
    return {
        str(us): withdrawals(
            run,
            surface,
            lab_z,
            seconds=seconds,
            step_us=us,
            only_out_still=us in (2000, 250),
        )
        for us in intervals
    }


def evaluate(job, *, on_release=False, withdraw_test=None):
    run = ArmRun(job)
    o = run.observe()
    policy = Gate()
    end = "timeout"
    while o.time_s < PLAN.limit_s - 1.0e-8:
        cmd = policy(o)
        if isinstance(cmd, Report):
            end = cmd.outcome
            break
        o = run.step(cmd.arm, on_release=on_release)
        if o is None:
            break
    if on_release:
        if o is not None or run.at_open is None:
            raise ValueError("Did not reproduce the first opening")
        return dict(
            job=asdict(job),
            first_s=run.at_open,
            outcome="first",
            deepest_mm=run.peak_depth,
            opened_mm2=run.opened_mm2,
            **tails(
                run.system, run._case.thickness_mm, seconds=run.system.breath.period_s
            ),
        )
    row = run.record(policy, end)
    if job.delay is not None:
        row["max_follow_error_mm"] = run.max_follow_error
        row["controller"] = "relative-feed/1"
    if withdraw_test:
        if end != "opened":
            raise ValueError("Expected the reference opening declaration")
        if withdraw_test == "steps":
            row["steps"] = withdrawal_steps(run, policy.surface, o.tip_mm[2])
        else:
            row["withdrawals"] = withdrawals(run, policy.surface, o.tip_mm[2])
        return row
    if end == "opened":
        row.update(
            tails(
                run.system, run._case.thickness_mm, seconds=run.system.breath.period_s
            )
        )
    if run.replay is not None and run.at_open is not None:
        # Last because this comparison restores the pre-opening checkpoint.
        row["replay"] = no_recoil(run)
    return row


def label(job):
    return (
        f"{job.case}-{job.size:.2f}-{job.phase}-{job.k}-{job.delay}"
        f"-{int(job.predict)}-{job.grid}-{round(job.dt * 1.0e6)}"
    )


def run_one(work):
    import json
    import time
    import traceback

    folder, job, instant, withdraw_test = work
    target = folder / (label(job) + ".json")
    if target.is_file():
        saved = json.loads(target.read_text())
        if saved.get("job") != asdict(job):
            raise ValueError("A run belongs to a different case")
        if job.delay is not None and saved.get("controller") != "relative-feed/1":
            raise ValueError(
                "Prior marker controller. Start these jobs in an empty folder."
            )
        return target.stem, "cached", 0.0
    start = time.monotonic()
    try:
        row = evaluate(job, on_release=instant, withdraw_test=withdraw_test)
        payload = json.dumps(row, allow_nan=False)
    except Exception:
        # Do not silently drop numerical failures. Retry by resuming with
        # the same arguments. The report requires every planned observation.
        with target.with_suffix(".log").open("a") as out:
            traceback.print_exc(file=out)
        return target.stem, "failed", time.monotonic() - start
    tmp = target.with_suffix(".part")
    tmp.write_text(payload + "\n")
    tmp.replace(target)
    return target.stem, row["outcome"], time.monotonic() - start


def main():
    from argparse import ArgumentParser
    from multiprocessing import get_context
    from pathlib import Path

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=GROUPS,
        default=["primary"],
    )
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    branch = parser.add_mutually_exclusive_group()
    branch.add_argument(
        "--withdraw",
        dest="withdraw_test",
        action="store_const",
        const="withdraw",
        help="Compare two distances and two motor commands at the declaration.",
    )
    branch.add_argument(
        "--withdraw-steps",
        dest="withdraw_test",
        action="store_const",
        const="steps",
        help="Refine just the post-declaration clock at the same retraction speed.",
    )
    branch.add_argument(
        "--at-opening",
        action="store_true",
        help="Repeat the primary trajectories with an immediate response at the true opening.",
    )
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = list(dict.fromkeys(j for group in args.groups for j in design(group)))
    output = args.folder
    withdraw_test = args.withdraw_test
    if args.at_opening or withdraw_test:
        import json

        if args.groups != ["primary"]:
            parser.error("Only the primary runs have additional branches")
        eligible = []
        for j in jobs:
            row = json.loads((args.folder / (label(j) + ".json")).read_text())
            if row["job"] != asdict(j):
                raise ValueError("A run belongs to a different case")
            if args.at_opening and row["first_s"] is not None:
                eligible.append(j)
            if (
                withdraw_test
                and j.size == 1.1
                and j.k in K
                and row["outcome"] == "opened"
            ):
                eligible.append(j)
        jobs = eligible
        output = args.folder / ("first" if args.at_opening else withdraw_test)
        output.mkdir(exist_ok=True)
    failures = 0
    with get_context("spawn").Pool(args.workers) as pool:
        pending = ((output, j, args.at_opening, withdraw_test) for j in jobs)
        for i, (key, end, duration) in enumerate(
            pool.imap_unordered(run_one, pending), 1
        ):
            print(i, len(jobs), key, end, round(duration, 2), flush=True)
            failures += int(end == "failed")
    if failures:
        raise SystemExit(f"{failures} failed runs. See their logs before publishing.")


if __name__ == "__main__":
    main()
