"""CPU practice on a moving lamina. No liquid, rendered frames, or leaderboard.

The motion, arm samples, contact test and terminal judge come from version 4.
Only the portion of the floor visible along unobstructed rays reaches the policy.
"""

from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates

from ..scope.material import CAM
from . import laminotomy as first
from . import laminotomy_four as four
from .coupled import shaft_radius
from .embed import Phantom
from .lamina import RADIUS, TOP

TASK = "l4-laminotomy/4-dry"
IDENTIFY_MM2 = 0.2
FINE = 3
RANGE_MM = np.arange(0.0, 16.0, 0.1)
PERIOD_US = 100_000


@dataclass(frozen=True, slots=True)
class Seen:
    area_mm2: float
    tissue: str | None


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    time_s: float
    tip_mm: tuple
    arm: np.ndarray
    bone_mm: float | None
    seen: Seen


@dataclass(frozen=True, slots=True)
class Report:
    outcome: str
    tissue: str

    def __post_init__(self):
        first.Report(self.outcome, self.tissue)


class Lens:
    """Inner-face area under the real scope, assuming perfectly clear water."""

    def __init__(self, world, thickness):
        self.world = world
        g = world.grid
        self.origin = np.array([a[0] for a in g.axes]) - TOP
        part = (np.arange(FINE) - (FINE - 1) / 2) * g.h / FINE
        x, y, dx, dy = np.meshgrid(
            g.axes[0] - TOP[0], g.axes[1] - TOP[1], part, part, indexing="ij"
        )
        self.floor = np.stack((x + dx, y + dy, np.full_like(x, -thickness)), axis=-1)
        self.lens = CAM.origin - TOP

    def area(self):
        w, g = self.world, self.world.grid
        left = g.solid * (1.0 - g.wear)
        shown = w.columns & (left.max(axis=2) < four.DRAWN)
        if not shown.any():
            return 0.0
        p = self.floor[shown].reshape(-1, 3)
        ray = self.lens - p
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        tip = w.drive.tip - TOP
        to = tip - p
        along = np.maximum((to * ray).sum(axis=1), 0.0)
        free = np.linalg.norm(to - along[:, None] * ray, axis=1) >= RADIUS
        if not free.any():
            return 0.0
        way = p[free, None] + RANGE_MM[:, None] * ray[free, None]
        apart = np.hypot(way[..., 0] - tip[0], way[..., 1] - tip[1])
        shaft = (apart < shaft_radius(RADIUS)) & (way[..., 2] > tip[2])
        way = way[~shaft.any(axis=1)]
        if not len(way):
            return 0.0
        cells = ((way - self.origin) / g.h).reshape(-1, 3).T
        bone = map_coordinates(left, cells, order=1).reshape(len(way), -1)
        visible = np.count_nonzero(bone.max(axis=1) < four.DRAWN)
        return float(visible) * (g.h / FINE) ** 2

    def read(self, below):
        area = self.area()
        return Seen(area, below if area > IDENTIFY_MM2 else None)


def verdict(end, report, below, opened_mm2, shown_mm2):
    """The /4 judge with a neutral bleed check and an explicit tissue name."""
    facts = dict(
        end=end,
        below=below,
        opened_mm2=opened_mm2,
        shown_mm2=shown_mm2,
        latent_bleed_ml_min=0.0,
        report=dict(asdict(report), bleeding="dry") if report else None,
    )
    decision = four.judge(facts)
    if decision["verdict"] == "completed" and report.tissue != "ligament":
        return dict(verdict="unnamed_tissue", success=False, harm=False)
    return {k: decision[k] for k in ("success", "harm", "verdict")}


class Dry(four.Laminotomy):
    """The same motion clock without a fluid clock or a suction tool."""

    task = TASK
    opened_mm2 = first.Laminotomy.opened_mm2

    def __init__(self, case, *, fast=True):
        if not isinstance(case, four.Case):
            raise ValueError("Expected a version 4 case")
        self._case = case
        self._shift = np.array([0.0, 0.0, case.rise_mm])
        self._phantom = Phantom(case.thickness_mm, case.below)
        self.machine = self._robot(
            case, start_mm=np.array(self.plan.start_mm) - self._shift, rpm=0.0
        )
        if fast:
            from .dry_native import accelerate

            accelerate(self.machine)
        # _arm uses the clock to seed the wrist. _watch also checks the mouth
        # of the tube, so park it above the work envelope.
        self.entry = SimpleNamespace(
            bath=SimpleNamespace(
                time_s=0.0,
                elapsed_us=0,
                total=round(self.plan.limit_s * 1e6),
                failure=None,
                motion=SimpleNamespace(mouth=(0.0, 0.0, 20.0)),
            )
        )
        self._watched = 0
        self.report = self._contact = self._deep_mm = None
        self._felt = None, 0.0
        self.lens = Lens(self.machine.world, case.thickness_mm)

    def observe(self):
        arm = self._arm()
        bone, visible = self.machine.tracker.read(self.entry.bath.time_s)
        return Observation(
            self.time_s,
            tuple(map(float, arm[-1, :3])),
            arm,
            bone if visible else None,
            self.lens.read(self._case.below),
        )

    def step(self, action):
        if self.done:
            raise ValueError("The episode is over")
        if isinstance(action, Report):
            self.report = action
        elif isinstance(action, four.Motion):
            if action.target_mm is not None:
                goal = np.asarray(action.target_mm, float) - self._shift
                action = replace(action, target_mm=tuple(map(float, goal)))
            clock = self.entry.bath
            self.machine.run(clock.elapsed_us + PERIOD_US, self._moves(action))
            clock.elapsed_us += PERIOD_US
            clock.time_s = clock.elapsed_us * 1e-6
            self._watch()
        else:
            raise ValueError("Expected an arm motion or a report")
        return self.observe()

    def result(self):
        if not self.done:
            raise ValueError("Scoring is only available at termination")
        stated = asdict(self.report) if self.report else None
        area = self.opened_mm2
        judged = verdict(self.end, self.report, self._case.below, area, self.shown_mm2)
        s = self.machine.tape.trial.samples
        return dict(
            task=TASK,
            end=self.end,
            report=stated,
            time_s=self.time_s,
            **judged,
            opened_mm2=area,
            peak_depth_mm=self._deep_mm,
            peak_n=float(s["load_n"].max(initial=0)),
            removed_mm3=float(s["removed_mm3"].sum()),
        )
