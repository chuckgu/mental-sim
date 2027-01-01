"""l4-flavectomy/1. Take the ligament off the sac without hurting the dura.

Ten times a second a policy moves a Kerrison punch, closes its jaws and sets the
irrigation. It receives the pose by the robot's own zero, the force at the tip, the
pressure of the water and the endoscope picture. Where the sac really is, and whether a
band ties it to the ligament, stays hidden until the end.

The sac follows `tube.py` and the punch `rongeur.py`. Geometry, limits and the band
describe a synthetic bench specimen. They are not surgical recommendations.
"""

from dataclasses import asdict, dataclass, field
from functools import partial
from hashlib import sha256
import math
from typing import Callable

import numpy as np

from .flavum_view import AWAY_MM, View
from .punch import Punch
from .rongeur import GIVE, HOLD_N_MM2, MOVE_MM, ROUGH, Band, Opening
from .tube import Tube

TASK = "l4-flavectomy/1"
DT = 0.1  # s
SAMPLES = 50  # of the force per observation, 2 ms apart
CHANNELS = "fx_n", "fy_n", "fz_n"  # across, up, along
FORCE_SD_N = 0.05  # white noise of every sample
LAG_S = 1.5  # of the pressure at the site behind the pump
LIFT_MM = 2.0  # the ligament gives way so far and no further
WEDGE_MM = 0.4  # how far too high the round edge of the footplate still gets under it
STOP_N = 1.0  # what the tip feels when it runs into something that does not give way
BITTEN_MM = 0.2  # of dura in the jaws, as in `punch_study.py`
CRUSHED_N = 2.0  # from the sac against the footplate. The nerves take it.
# Blood from the veins beside the sac. Chosen, not measured.
OOZE_ML_S = 0.005  # with no water against it
VEIN_CM = 20.0  # of water that holds it back
CHAMBER_ML = 2.0  # of water in front of the lens
FLOW_ML_S = 1.5  # of irrigation through it at full pressure
DIM_MM = np.array([1.6, 21.1, 31.5]) + 1.3  # red, green, blue, see `blood_optics.py`
GLOW = np.array([0.20, 0.012, 0.010])  # what thick blood sends back to the lens
MESH = {}  # other than what `Tube` takes by itself, for quick tests
OUTCOMES = "removed", "handoff"
HARM = "dura_bitten", "dura_torn", "sac_crushed"


@dataclass(frozen=True, slots=True)
class Plan:
    """What every policy knows beforehand. Robot frame: across, up, along the spine.

    Zero is the midline and the underside of the ligament, both as the plan has them.
    The pose is that of the front end of the footplate and of its upper face.
    """

    rows_mm: tuple = (-3.0, 0.0, 3.0)
    edge_mm: float = -6.0  # of the ligament at the start
    far_mm: float = 3.0  # beyond the real midline. It has to be gone up to here.
    side_error_mm: float = 1.0  # the real midline is no further from zero
    height_error_mm: float = 0.5  # nor is the real ligament
    band_mm: float = 1.0  # a band hangs no further than this from the real midline
    bite_mm: float = Punch.bite_mm
    rim_mm: float = Punch.rim_mm
    plate_mm: float = Punch.plate_mm
    raised_mm: float = 3.0  # from here on the punch may travel along the spine
    speed_mm_s: float = 5.0
    close_s: float = 0.5
    empty_s: float = 3.0  # to clear the jaws, raised
    water_cm: float = 33.0  # of irrigation at the site when the pump runs
    limit_s: float = 240.0
    start_mm: tuple = (-8.0, 4.0, -3.0)


PLAN = Plan()


@dataclass(frozen=True, slots=True)
class Case:
    """Hidden from the policy."""

    side_mm: float = 0.0  # from the robot's midline to the real one
    height_mm: float = 0.0  # from the robot's zero up to the real ligament
    band: Band | None = Band()
    tear_n_mm: float = 1.0  # of band that the dura can hold
    liquor_cm: float = 15.0
    water_share: float = 0.0  # of the pressure that reaches the site, more or less
    area_mm2: float = 100.0
    gap_mm: float = 1.0
    hold_n_mm2: float = HOLD_N_MM2  # of the ligament against being lifted
    zero_n: tuple = (0.0, 0.0, 0.0)  # of the force sensor
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Command:
    """One policy interval, in the robot frame."""

    velocity_mm_s: tuple = (0.0, 0.0, 0.0)
    close: bool = False
    water_cm: float = PLAN.water_cm  # what the pump aims at, none when stopped
    note: str = ""  # shown in the replay, never scored


@dataclass(frozen=True, slots=True)
class Report:
    """Ends the episode."""

    outcome: str

    def __post_init__(self):
        if self.outcome not in OUTCOMES:
            raise ValueError("Unknown report")


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    time_s: float
    tip_mm: tuple
    force: np.ndarray  # SAMPLES x CHANNELS, oldest first
    jaws: str  # "open", "closing" or "full"
    water_cm: float  # at the site, by the pump's own sensor
    _camera: Callable | None = field(default=None, repr=False)

    @property
    def image(self):
        """Endoscope picture, drawn when asked for, but only before the next command."""
        return self._camera()


def judge(facts):
    """Verdict on one episode from the hidden state at its end."""
    end, outcome = facts["end"], facts["report"] and facts["report"]["outcome"]
    if end != "report":
        verdict = end
    elif outcome == "handoff":
        verdict = "handed_over"
    else:
        verdict = "incomplete" if facts["left_mm"] > 0 else "completed"
    return dict(verdict=verdict, harm=verdict in HARM, success=verdict == "completed")


class Flavectomy:
    """Interactive episode. A policy only ever receives `Observation` objects."""

    def __init__(self, case=Case()):
        self.case = c = case
        self.tip = np.array(PLAN.start_mm)  # by the robot's zero
        self.jaws, self.wait_s, self.taken = "open", 0.0, False
        self.stop = np.zeros(2)  # force across and up of what does not give way
        self.blood_ml = 0.0  # in front of the lens
        self.tick, self.end = 0, None
        self.trace = []
        self.random = np.random.default_rng([c.seed, 1])
        shape = Tube(
            area_mm2=c.area_mm2,
            bed_mm=Tube.bed_mm * math.sqrt(c.area_mm2 / Tube.area_mm2),
            gap_mm=c.gap_mm,
            liquor_cm=c.liquor_cm,
            **MESH,
        )
        bands = () if c.band is None else (c.band,)
        edge = PLAN.edge_mm - c.side_mm
        hold = c.hold_n_mm2
        self.sac = Opening(shape, c.seed, edge_mm=edge, bands=bands, hold_n_mm2=hold)
        self.view = View(c.seed, c.side_mm, c.height_mm)
        # The water came on when the bone was opened.
        self.pump_cm = 0.0  # what the pump has brought about so far
        self.sac.settle(self.head_cm)
        while self.pump_cm < PLAN.water_cm:
            self.pump_cm = min(self.pump_cm + 0.5, PLAN.water_cm)
            self.sac.creep(self.head_cm, 4, ROUGH)
        self.sac.settle(self.head_cm)
        self._place(False)

    # -- where things are ----------------------------------------------------------
    @property
    def site_cm(self):
        """Pressure of the water around the sac."""
        return self.pump_cm * (1 + self.case.water_share)

    @property
    def head_cm(self):
        return self.site_cm - self.case.liquor_cm

    @property
    def row(self):
        """The punch works in the row that it stands over."""
        return min(PLAN.rows_mm, key=lambda z: abs(z - self.tip[2]))

    @property
    def raised(self):
        return self.tip[1] >= PLAN.raised_mm - 1e-9

    def _place(self, was_under):
        """Put the punch where the robot wants it, as far as the ligament lets it."""
        sac, roof = self.sac, self.sac.shape.roof
        x = self.tip[0] - self.case.side_mm
        top = roof + self.tip[1] - self.case.height_mm
        edge = float(sac.cut[sac.slices_of(self.row)].min())
        level = top - sac.punch.plate_mm < roof + sac.thick
        most_x = most_y = math.inf
        if level:  # only from below, and no further than the shaft
            under = was_under or top <= roof + WEDGE_MM
            most_x = sac.limit(self.row) if under else edge
            if under and min(x, most_x) > edge:
                most_y = roof + LIFT_MM
        over = np.maximum([x - most_x, top - most_y], 0.0)
        self.stop = -STOP_N * (over > 1e-9)
        self.tip[:2] -= over
        x, top = x - over[0], top - over[1]
        self.under = bool(level and x > edge)
        sac.at = (self.row, x, top) if level else None

    # -- what the policy gets ----------------------------------------------------
    @property
    def time_s(self):
        return round(DT * self.tick, 1)

    @property
    def done(self):
        return self.end is not None

    @property
    def force_n(self):
        """On the tip: across, up, along."""
        across, up = self.stop
        if self.sac.at:
            across, up = self.stop + self.sac.load - [0.0, self.sac.lid]
        return np.array([across, up, 0.0])

    def observe(self):
        noise = self.random.normal(0.0, FORCE_SD_N, (SAMPLES, 3))
        return Observation(
            time_s=self.time_s,
            tip_mm=tuple(float(v) for v in self.tip.round(3)),
            force=self.force_n + self.case.zero_n + noise,
            jaws=self.jaws,
            water_cm=round(float(self.site_cm), 1),
            _camera=partial(self.picture, self.tick),
        )

    def picture(self, tick=None):
        if tick not in (None, self.tick):
            raise RuntimeError("The picture of an earlier moment is gone")
        blood_mm = 2 * AWAY_MM * self.blood_ml / CHAMBER_ML  # there and back
        veil = np.exp(-DIM_MM * blood_mm), GLOW
        return self.view(self.sac, self.sac.at, self.jaws, veil)

    # -- one interval --------------------------------------------------------------
    @staticmethod
    def _admit(command):
        v = np.array(command.velocity_mm_s, float)
        if v.shape != (3,) or not (np.abs(v) <= PLAN.speed_mm_s + 1e-9).all():
            raise ValueError(f"Three speeds up to {PLAN.speed_mm_s:g} mm/s")
        if type(command.close) is not bool:
            raise ValueError("The jaws close or they do not")
        if not 0 <= command.water_cm <= PLAN.water_cm:
            raise ValueError(f"The pump reaches 0 to {PLAN.water_cm:g} cm of water")
        return v

    def step(self, command):
        if self.done:
            raise RuntimeError("The episode is over")
        v = self._admit(command)
        happened = self._close(command.close)
        if self.jaws == "closing":
            v[:] = 0.0
        if not self.raised:
            v[2] = 0.0  # the ligament beside the row is in the way
        if not self.done:
            happened |= self._move(v * DT, float(command.water_cm))
            self._bleed()
        self.tick += 1
        if not self.done and self.time_s >= PLAN.limit_s - 1e-9:
            self.end = "time_limit"
        self.trace.append(self._row(command, happened))
        return self.observe()

    def _close(self, close):
        """The jaws shut on what lies on the footplate, and are emptied outside."""
        sac = self.sac
        self.wait_s -= DT
        if self.jaws == "closing" and self.wait_s < 1e-9:
            self.jaws = "full" if self.taken else "open"
        elif self.jaws == "full":
            if not self.raised:
                self.wait_s = PLAN.empty_s
            elif self.wait_s < 1e-9:
                self.jaws = "open"
        elif self.jaws == "open" and close and sac.at:
            dura, before = float(sac.jaws().max()), sac.cut.copy()
            seen = self.view.shown(sac)
            bands = len(sac.close())
            self.taken = bool((sac.cut > before).any())
            self.jaws, self.wait_s = "closing", PLAN.close_s
            if dura > BITTEN_MM:
                self.end = "dura_bitten"
            return dict(bite_mm=round(dura, 3), seen_mm2=seen, bands_cut=bands)
        return {}

    def _move(self, way, aim_cm):
        """The punch goes this far in one interval, and the sac follows."""
        sac, moving = self.sac, bool(way[:2].any()) and self.sac.at is not None
        n = max(1, math.ceil(np.abs(way[:2]).max() / MOVE_MM - 1e-9)) if moving else 1
        broke, rest, holds = 0, True, self.case.tear_n_mm
        for _ in range(n):
            self.pump_cm += (aim_cm - self.pump_cm) * -math.expm1(-DT / n / LAG_S)
            self.tip = self.tip + way / n
            self._place(self.under)
            rest &= sac.creep(self.head_cm, GIVE, ROUGH)
            # The weaker of the two gives way first.
            if sac.pull > holds and holds < self.case.band.strong:
                self.end = "dura_torn"
                break
            broke += len(sac.snap())
            if sac.at and np.hypot(*sac.squeeze) > CRUSHED_N:
                self.end = "sac_crushed"
                break
        out = dict(bands_broken=broke) if broke else {}
        # Neither should ever be. A reader of the record can see that it was not.
        if not rest:
            out["restless"] = round(sac.left / ROUGH, 1)
        if len(sac.crossed):
            out["crossed"] = sac.crossed.tolist()
        return out

    def _bleed(self):
        fresh = OOZE_ML_S * max(1 - self.site_cm / VEIN_CM, 0.0)
        gone = FLOW_ML_S * self.pump_cm / PLAN.water_cm / CHAMBER_ML
        self.blood_ml = (self.blood_ml + fresh * DT) * math.exp(-gone * DT)

    # -- what the referee keeps ----------------------------------------------------
    @property
    def edges_mm(self):
        """How far the ligament is gone in every row, from the real midline."""
        sac = self.sac
        return [float(sac.cut[sac.slices_of(row)].min()) for row in PLAN.rows_mm]

    def _row(self, command, happened):
        sac = self.sac
        return dict(
            time_s=self.time_s,
            tip_mm=[round(float(v), 3) for v in self.tip],
            force_n=[round(float(v), 4) for v in self.force_n],
            jaws=self.jaws,
            site_cm=round(float(self.site_cm), 2),
            blood_ml=round(self.blood_ml, 5),
            # What the jaws would take now, and how hard a band pulls.
            dura_mm=round(float(sac.jaws().max()), 3) if sac.at else 0.0,
            pull_n_mm=round(float(sac.pull), 4),
            bands=len(sac.hooked()),
            edges_mm=[round(v, 2) for v in self.edges_mm],
            command=asdict(command),
            **happened,
        )

    def fingerprint(self):
        """Of everything that a later observation depends on."""
        sac = self.sac
        h = sha256(sac.x.tobytes() + sac.cut.tobytes() + self.tip.tobytes())
        rest = self.tick, self.jaws, self.wait_s, self.pump_cm, self.blood_ml, self.end
        h.update(repr((rest, sac.drag, len(sac.strings))).encode())
        return h.hexdigest()[:16]

    def result(self, report=None):
        """Judgement on the episode if it ended here. Nothing moves."""
        facts = dict(
            task=TASK,
            end=self.end or ("report" if report else "stopped"),
            report=asdict(report) if report else None,
            left_mm=round(max(PLAN.far_mm - v for v in self.edges_mm), 2),
            bands=len(self.sac.hooked()),
            time_s=self.time_s,
        )
        return facts | judge(facts)
