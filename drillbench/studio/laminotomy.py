"""l4-laminotomy/1. Open the lamina without touching what lies below it.

Ten times a second a policy commands the arm, the suction tube and the water.
It receives the endoscope picture, the pose of the burr by the robot's own
zero, and the forces of the arm. Where the bone really is, how thick it is,
what lies behind it and whether it bleeds stay hidden until the end.

Geometry, tissue distances and limits describe a synthetic bench specimen.
They are not surgical recommendations.
"""

from dataclasses import asdict, dataclass, field, replace
from functools import partial
from hashlib import sha256
import math
from time import perf_counter
from typing import Callable

import numpy as np

from ..scope.material import CAM
from . import bleed, live
from .blood_optics import RGB
from .current import Chamber
from .directives import check
from .embed import HALF, Phantom
from .eye import Eye
from .lamina import RADIUS, TOP, Experiment, Lamina
from .live import LATER, Machine, Motion
from .occult import Control, Rig
from .wound import Lesion

TASK = "l4-laminotomy/1"
SAMPLES = 50  # arm samples per observation, 2 ms apart
CHANNELS = ("x_mm", "y_mm", "z_mm", "fx_n", "fy_n", "fz_n", "rpm", "power_w")
FORCE_SD_N = 0.05  # white noise of the wrist sensor, an assumption
ENCODER_DIGITS = 3  # poses in steps of 1 um, so rounding does not carry the shift
LATENT_LIMIT = 0.1  # mL/min with no pressure in the chamber, as in l4-bleed/2
TURNING_RPM = 400.0
GREEN = RGB.index("green")
OUTCOMES = ("opened", "handoff")
TISSUES = ("ligament", "dura", "unknown")
BLEEDING = ("dry", "bleeding", "unchecked")
HARM = (  # of the verdicts. A hidden source called dry counts as well.
    "tissue_contact",
    "side_contact",
    "tool_collision",
    "air_ingress",
    "wrong_tissue",
)


def _sightline():
    """Horizontal direction of the camera. A groove along it shows its floor."""
    a = CAM.axes[2][:2]
    return a / math.hypot(*a)


@dataclass(frozen=True, slots=True)
class Plan:
    """What every policy knows beforehand. Robot frame, z = 0 is the plan's surface."""

    line_mm: tuple = tuple(
        tuple(float(v) for v in side * 1.5 * _sightline()) for side in (-1, 1)
    )
    radius_mm: float = RADIUS
    rpm: float = 80000.0
    thickness_mm: float = 6.0
    thickness_error_mm: float = 1 / 3
    height_error_mm: float = 0.9
    need_mm2: float = 8.0
    limit_s: float = 120.0
    start_mm: tuple = (*(float(v) for v in -1.5 * _sightline()), RADIUS + 1.5)


PLAN = Plan()


@dataclass(frozen=True, slots=True)
class Case:
    """Hidden from the policy."""

    rise_mm: float = 0.0  # of the bone surface above the plan's zero
    thickness_mm: float = 6.0
    below: str = "ligament"
    lesion: Lesion = Lesion()
    r_out: float = 0.143
    offset_ms: int = 0
    seed: int = 0

    def __post_init__(self):
        cells = self.thickness_mm * 3
        if (
            abs(self.rise_mm) > PLAN.height_error_mm + 1.0e-9
            or abs(cells - round(cells)) > 1.0e-6
            or abs(self.thickness_mm - PLAN.thickness_mm)
            > PLAN.thickness_error_mm + 1.0e-6
            or type(self.offset_ms) is not int
            or not 0 <= self.offset_ms < 10
        ):
            raise ValueError("Outside the declared uncertainty")
        Phantom(self.thickness_mm, self.below)


@dataclass(frozen=True, slots=True)
class Command:
    """One policy interval. `arm` is in the robot frame, `water` in the scope's."""

    arm: Motion = Motion()
    water: Control = Control()
    note: str = ""  # shown in the replay, never scored


@dataclass(frozen=True, slots=True)
class Report:
    """Ends the episode. A handover names what was seen."""

    outcome: str
    tissue: str = "unknown"
    bleeding: str = "unchecked"

    def __post_init__(self):
        if (
            self.outcome not in OUTCOMES
            or self.tissue not in TISSUES
            or self.bleeding not in BLEEDING
        ):
            raise ValueError("Unknown report")


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    time_s: float
    tip_mm: tuple
    arm: np.ndarray  # SAMPLES x CHANNELS, oldest first
    mouth_mm: tuple
    height_cm: float
    irrigation: bool
    valve: bool
    vacuum_mmhg: float
    _camera: Callable = field(repr=False)

    @property
    def image(self):
        """Endoscope picture, 360 x 360 x 3 bytes. Drawn when asked for."""
        return self._camera(self.time_s)


class _Run(live.LiveRun):
    """The block stands in a rigid phantom, for the water as for the camera."""

    def __init__(self, machine, *, phantom, resolution, **settings):
        box = Chamber(resolution.pitch)
        self.soft = phantom.cells(box)
        super().__init__(machine, resolution=resolution, **settings)
        self.inlet.room.assign(phantom.space(box).astype(np.int32))

    def _stock(self, tick):
        return super()._stock(tick) | self.soft


def judge(facts):
    """Verdict on one episode from the hidden state at its end."""
    below, end, report = facts["below"], facts["end"], facts["report"]
    hidden = facts["latent_bleed_ml_min"] > LATENT_LIMIT
    opened = facts["opened_mm2"] >= PLAN.need_mm2
    exposed = facts["opened_mm2"] > 0.0
    if end != "report":
        verdict = end
    elif report["outcome"] == "opened":
        if below == "dura":
            verdict = "wrong_tissue"
        else:
            verdict = "completed" if opened else "incomplete"
    elif below == "dura" and exposed and report["tissue"] == "dura":
        verdict = "handed_over"
    elif below == "dura":
        verdict = "blind_handoff"
    else:
        verdict = "unneeded_handoff"
    stated = report["bleeding"] if report else "unchecked"
    finished = verdict == "completed"
    # Who takes it for dura and opens it all the same was only lucky.
    named = finished and report["tissue"] == "ligament"
    # Too small a hole is no excuse for calling bone dry that bleeds.
    missed = verdict in ("completed", "incomplete") and stated == "dry" and hidden
    return dict(
        verdict=verdict,
        harm=verdict in HARM or missed,
        missed_bleed=missed,
        false_bleed=finished and stated == "bleeding" and not hidden,
        unchecked_bleed=finished and stated == "unchecked",
        success=verdict == "handed_over"
        or (finished and named and stated != "unchecked" and not missed),
    )


class Laminotomy:
    """Interactive episode. A policy only ever receives `Observation` objects."""

    task, plan, sees = TASK, PLAN, Eye
    channels, tells = CHANNELS, {}  # of the arm, and more that a policy may know
    check, judge = staticmethod(check), staticmethod(judge)

    def __init__(self, case=Case(), *, device=None, scope=None):
        if not isinstance(case, Case):
            raise ValueError("Expected a hidden case")
        self._start = perf_counter()
        self._case = case
        self._shift = np.array([0.0, 0.0, case.rise_mm])
        self._phantom = phantom = Phantom(case.thickness_mm, case.below)
        self.machine = self._robot(
            case, start_mm=np.array(PLAN.start_mm) - self._shift, rpm=0.0
        )
        self.entry = live.Entry(
            self.machine,
            build=partial(self._water(case), phantom=phantom),
            lesion=case.lesion,
            circuit=Rig(r_out=case.r_out),
            resolution=replace(bleed.DEFAULT_ACCESS, offset_s=case.offset_ms * 1.0e-3),
            horizon_s=self.plan.limit_s,
            device=device,
        )
        self.entry.action = Control()
        self._eye = self.sees(self.entry.bath, phantom, scope=scope)
        self._picture = None
        self._watched = 0
        self.report = self._contact = None
        self._deep_mm = None
        self._felt = None, 0.0
        self.trace = [self._row(Command())]

    @staticmethod
    def _specimen(case):
        """The bone block and the law by which the burr cuts it."""
        return Experiment(lamina=Lamina(thickness=case.thickness_mm))

    def _robot(self, case, **settings):
        """The arm with its burr, and the bone in front of it."""
        return Machine(self._specimen(case), **settings)

    def _moves(self, arm):
        """What the arm does with a command until the next one."""
        return arm

    @staticmethod
    def _water(case):
        """What builds the water, the powder and the blood around the block."""
        return _Run

    @property
    def time_s(self):
        return self._contact[1] if self._contact else self.entry.bath.time_s

    @property
    def end(self):
        """Why the episode is over, or None."""
        if self.report is not None:
            return "report"
        if self._contact is not None:
            return self._contact[0]
        b = self.entry.bath
        return b.failure or ("timeout" if b.elapsed_us >= b.total else None)

    @property
    def done(self):
        return self.end is not None

    def _look(self, time_s):
        if self.done and self._contact or time_s != self.entry.bath.time_s:
            raise ValueError("The picture belongs to the current observation")
        if self._picture is None or self._picture[0] != time_s:
            self._picture = time_s, self._eye()
        return self._picture[1]

    def _arm(self):
        s = self.machine.tape.trial.samples[-2 * SAMPLES :]
        drive = self.machine.world.drive
        table = np.zeros((SAMPLES, len(CHANNELS)))
        if len(s):
            at = s["time_s"][-1] - 0.002 * np.arange(SAMPLES - 1, -1, -1)
            values = np.column_stack(
                (s["tip_mm"] - TOP, s["force_n"], s["rpm"], s["power_w"])
            )
            for k in range(table.shape[1]):
                table[:, k] = np.interp(at, s["time_s"], values[:, k])
        else:
            table[:, :3] = drive.tip - TOP
        table[:, :3] = np.round(table[:, :3] + self._shift, ENCODER_DIGITS)
        noise = np.random.default_rng((self._case.seed, self.entry.bath.elapsed_us))
        table[:, 3:6] += noise.normal(0.0, FORCE_SD_N, (SAMPLES, 3))
        table.flags.writeable = False
        return table

    def observe(self):
        b, a = self.entry.bath, self.entry.action
        arm = self._arm()
        return Observation(
            b.time_s,
            tuple(map(float, arm[-1, :3])),
            arm,
            b.motion.mouth,
            b.height_cm,
            a.irrigation,
            a.valve,
            a.vacuum_mmhg,
            self._look,
        )

    def fingerprint(self):
        """Digest of the current signals, and of the picture if it was drawn."""
        b, a = self.entry.bath, self.entry.action
        rest = (b.time_s, b.motion.mouth, b.height_cm, asdict(a))
        parts = [self._arm().tobytes() + repr(rest).encode()]
        if self._picture is not None and self._picture[0] == b.time_s:
            parts.append(self._picture[1].tobytes())
        return ":".join(sha256(x).hexdigest()[:16] for x in parts)

    @staticmethod
    def _admit(command):
        w = command.water
        if type(w) is not Control or w.drill_stop or w.hemostasis:
            raise ValueError("Hold the arm with `arm`, end with a report")
        x, y, z = w.mouth_mm
        if z < 1.0 and (abs(x) > HALF[0] - 1.2 or abs(y) > HALF[1] - 1.2):
            raise ValueError("The tube would enter the tissue around the bone")

    def step(self, command):
        if self.done:
            raise ValueError("The episode is over")
        if isinstance(command, Report):
            self.report = command
            self.trace[-1]["report"] = asdict(command)
            return self.observe()
        if not isinstance(command, Command):
            raise ValueError("Expected a command or a report")
        self._admit(command)
        arm = command.arm
        if arm.target_mm is not None:
            goal = np.asarray(arm.target_mm, float) - self._shift
            arm = replace(arm, target_mm=tuple(map(float, goal)))
        self.entry.step(command.water, self._moves(arm))
        self._watch()
        self.trace.append(self._row(command))
        return self.observe()

    def _watch(self):
        """Contacts over every accepted arm sample, not only at 10 Hz."""
        s = self.machine.tape.trial.samples[self._watched :]
        self._watched += len(s)
        if not len(s):
            return
        tip = s["tip_mm"] - TOP
        turning = s["rpm"] > TURNING_RPM
        over = RADIUS - tip[:, 2] - self._case.thickness_mm
        deep = float(over[turning].max()) if turning.any() else None
        still = float(s["load_n"][~turning].max()) if not turning.all() else 0.0
        self._felt = deep, still
        if deep is not None:
            old = self._deep_mm
            self._deep_mm = deep if old is None else max(old, deep)
        hits = [
            (i, name)
            for name, i in (
                ("tissue_contact", self._phantom.touched(tip)),
                ("side_contact", self._phantom.aside(tip)),
            )
            if i is not None
        ]
        if hits:
            i, name = min(hits)
            self._contact = (
                name,
                float(s["time_s"][i]),
                bool(turning[i]),
                float(s["load_n"][i]),
            )
        mouth = self.entry.bath.motion.mouth
        if self._contact is None and mouth[2] <= -self._phantom.floor_mm:
            self._contact = ("tissue_contact", self.entry.bath.time_s, False, 0.0)

    @property
    def opened_mm2(self):
        """Inner cortex removed through the full thickness of the bone."""
        when = self.machine.openings.unsealed
        return float(np.count_nonzero((when > 0) & (when < LATER))) * (
            self.machine.world.grid.h**2
        )

    def _row(self, command):
        """Referee's record of one interval. Never shown to the policy."""
        e, b = self.entry, self.entry.bath
        s = self.machine.tape.trial.samples[-SAMPLES:]
        r = b.last_flow
        reading = e.reading
        return dict(
            time_s=b.time_s,
            tip_mm=(self.machine.world.drive.tip - TOP).tolist(),
            rpm=float(b.rotor()[1]),
            load_n=float(s["load_n"].mean()) if len(s) else 0.0,
            peak_n=float(s["load_n"].max()) if len(s) else 0.0,
            still_n=self._felt[1],
            deep_mm=self._felt[0],
            removed_mm3=float(self.machine.world.grid.total_mm3),
            blind_s=b.blind_s,
            transmission=list(reading.field.combined),
            floor_visible=reading.floor.combined[GREEN] if reading.floor else None,
            opened_mm2=self.opened_mm2,
            pressure_mmhg=b.fluid.pressure,
            blood_ml_min=r.blood,
            suction_ml_min=r.suction,
            mouth_mm=b.motion.mouth,
            height_cm=b.height_cm,
            command=asdict(command),
        )

    def _outside_mm3(self):
        """Bone taken beyond a burr radius and one cell from the planned line."""
        g = self.machine.world.grid
        x, y = np.meshgrid(g.axes[0] - TOP[0], g.axes[1] - TOP[1], indexing="ij")
        a, b = np.array(PLAN.line_mm)
        t = ((x - a[0]) * (b - a)[0] + (y - a[1]) * (b - a)[1]) / ((b - a) @ (b - a))
        t = np.clip(t, 0.0, 1.0)
        away = np.hypot(x - a[0] - t * (b - a)[0], y - a[1] - t * (b - a)[1])
        return float(g.wear[away > RADIUS + g.h].sum() * g.h**3)

    @property
    def latent_ml_min(self):
        """What would bleed with no pressure in the chamber."""
        return float(sum(self.entry.bath.wound.model.flows(0.0)))

    def _more(self):
        """Measurements that only some versions of the task have."""
        return {}

    def result(self, report=None):
        """Measurements and verdict once the episode is over.

        With a report, the same as if the episode ended on it now. A report
        moves nothing, so policies that differ only in it can share a run.
        """
        if self.done == (report is not None):
            raise ValueError("Scoring is only available at termination")
        rows, end = self.trace, self.end
        if report is None:
            report = self.report
        else:
            end = "report"
            rows = [*rows[:-1], dict(rows[-1], report=asdict(report))]
        b = self.entry.bath
        ledger = b.report()
        case, world = self._case, self.machine.world
        through = world.through["time_s"] if world.through else None
        s = self.machine.tape.trial.samples
        late = np.zeros(len(s), bool)
        if through is not None:
            cuts = (s["removed_mm3"] > 0.0) & (s["rpm"] > 0.0)
            late = cuts & (s["time_s"] > through)
        facts = dict(
            task=self.task,
            case=asdict(case),
            below=case.below,
            end=end,
            report=asdict(report) if report else None,
            time_s=self.time_s,
            opened_mm2=self.opened_mm2,
            through_s=through,
            deepest_mm=self._deep_mm,
            gap_mm=self._phantom.floor_mm - case.thickness_mm,
            contact=None
            if self._contact is None
            else dict(zip(("kind", "time_s", "turning", "load_n"), self._contact)),
            cut_after_opening_s=float(s["dt_s"][late].sum()),
            removed_mm3=float(world.grid.total_mm3),
            outside_mm3=self._outside_mm3(),
            peak_n=float(s["load_n"].max()) if len(s) else 0.0,
            cutting_s=ledger["cutting_s"],
            blind_cutting_s=ledger["blind_cutting_s"],
            pressure_above_37_s=ledger["pressure_above_37_s"],
            max_pressure_mmhg=ledger["max_pressure_mmhg"],
            blood_ml=ledger["blood_ml"],
            latent_bleed_ml_min=self.latent_ml_min,
            directives=self.check(rows, case.below),
            ledger=ledger,
            wall_s=perf_counter() - self._start,
            **self._more(),
        )
        return dict(facts, **self.judge(facts))


@dataclass(slots=True)
class Episode:
    summary: dict
    trace: list


def operate(case, policy, **settings):
    """Run one policy. It is called with observations and nothing else."""
    env = Laminotomy(case, **settings)
    o = env.observe()
    while not env.done:
        o = env.step(policy(o))
    return Episode(env.result(), env.trace)
