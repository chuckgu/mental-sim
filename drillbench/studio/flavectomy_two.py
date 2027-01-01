"""The same ligament with a lens that can look under it: l4-flavectomy/2.

Version 1 was seen from above, where the ligament hides the sac. Nearly all that its
policies knew of the dura came from the force on the footplate. Here the robot may put
the lens below the edge of the ligament for as long as the water keeps the sac away from
there. From there one sees where the dura and the band hang on it. In some patients a
small artery bleeds against the water, and then one sees less, or nothing. Everything
else is version 1.
"""

from dataclasses import dataclass
from functools import partial
from hashlib import sha256

import numpy as np

from . import flavectomy as one
from .flavectomy import CHAMBER_ML, DIM_MM, DT, GLOW, PLAN, Flavectomy
from .flavum_view import AWAY_MM
from .rongeur import part
from .underside import SIZE, Underside

TASK = "l4-flavectomy/2"
LENSES = "above", "below"
LENS_S = 1.0  # from one place to the other
ROOM_CM = 20.0  # of water at the site. With less the sac comes back to where it stands.
TOUCH_MM = 0.5  # dura this close to the underside of the ligament hangs on it
CUT_MM = 0.05  # a shorter bite takes nothing
SEEN_MM = 10.0  # from the lens to what it has to see


@dataclass(frozen=True, slots=True)
class Case(one.Case):
    """Hidden from the policy."""

    leak_ml_s: float = 0.0  # of a small artery, with no water against it
    artery_cm: float = 80.0  # of water that would hold it back


@dataclass(frozen=True, slots=True)
class Command(one.Command):
    lens: str = "above"  # where it should be


@dataclass(frozen=True, slots=True, eq=False)
class Observation(one.Observation):
    lens: str = "above"  # or "below", or "moving"


class FlavectomyTwo(Flavectomy):
    """Interactive episode. A policy only ever receives `Observation` objects."""

    def __init__(self, case=Case()):
        self.lens, self.aim, self.left_s = "above", "above", 0.0
        super().__init__(case)
        self.below = Underside(case.seed, case.side_mm, case.height_mm)

    # -- what the policy gets ----------------------------------------------------
    def observe(self):
        seen = super().observe()
        return Observation(
            **{k: getattr(seen, k) for k in ("time_s", "tip_mm", "force", "jaws")},
            water_cm=seen.water_cm,
            lens=self.lens,
            _camera=partial(self.picture, self.tick),
        )

    def picture(self, tick=None):
        if tick not in (None, self.tick):
            raise RuntimeError("The picture of an earlier moment is gone")
        if self.lens == "moving":
            return np.zeros((SIZE, SIZE, 3), np.uint8)
        if self.lens == "above":
            return super().picture()
        veil = self.through(AWAY_MM), GLOW
        return self.below(self.sac, self.row, self.sac.at, self.jaws, veil)

    def through(self, mm):
        """Share of red, green and blue light left after this way there and back."""
        return np.exp(-DIM_MM * 2 * mm * self.blood_ml / CHAMBER_ML)

    # -- one interval --------------------------------------------------------------
    @staticmethod
    def _admit(command):
        if command.lens not in LENSES:
            raise ValueError("The lens stands above or below")
        return Flavectomy._admit(command)

    def step(self, command):
        if not isinstance(command, Command):  # of version 1, without a lens
            command = Command(*(getattr(command, k) for k in one.Command.__slots__))
        if not self.done:
            self._admit(command)
            self._look(command.lens)
        return super().step(command)

    def _look(self, aim):
        """The lens goes where it should. When the water falls it comes up by itself."""
        aim = aim if self.site_cm >= ROOM_CM else "above"
        if aim != self.aim:
            self.aim, self.lens, self.left_s = aim, "moving", LENS_S
        elif self.lens == "moving":
            self.left_s -= DT
            if self.left_s < 1e-9:
                self.lens = aim

    def _bleed(self):
        super()._bleed()
        c = self.case
        self.blood_ml += c.leak_ml_s * max(1 - self.site_cm / c.artery_cm, 0.0) * DT

    # -- what the referee keeps ----------------------------------------------------
    def room_mm(self, under):
        """How far the ligament is free from its edge to the first dura or band on it.

        `under`: height of its lower side in every slice.
        """
        sac, out = self.sac, []
        hooks = {i: b.x_mm for i, b in sac.hooked()}
        for row in PLAN.rows_mm:
            i = sac.slices_of(row)
            a = sac.wall[i][..., :2]
            b = np.roll(a, -1, axis=1)
            edge, low = sac.cut[i][:, None], under[i][:, None] - TOUCH_MM
            there = part(a, b, (0, edge, 1), (1, low, 1))
            ends = [a[..., 0] + t * (b - a)[..., 0] for t in there]
            first = [np.minimum(*ends)[there[1] > there[0]].min(initial=np.inf)]
            first += [hooks[k] for k in i if k in hooks]
            out.append(float(min(first) - sac.cut[i].min()))
        return [round(v, 2) if v < 99 else None for v in out]

    @property
    def gap_mm(self):
        """From the footplate up to the ligament as it hangs by itself. None as long as
        the jaws would take nothing of it."""
        sac = self.sac
        if sac.at is None:
            return None
        row, x, top = sac.at
        if x - PLAN.rim_mm < sac.cut[sac.slices_of(row)].min() + CUT_MM:
            return None
        return round(max(float(sac.shape.roof - top), 0.0), 2)

    def _row(self, command, happened):
        row, sac = super()._row(command, happened), self.sac
        more = dict(room_mm=self.room_mm(sac.shape.roof + sac.rise), gap_mm=self.gap_mm)
        return row | dict(
            lens=self.lens, clear=round(float(self.through(SEEN_MM)[1]), 3), **more
        )

    def fingerprint(self):
        more = repr((self.lens, self.aim, round(self.left_s, 3)))
        return sha256((super().fingerprint() + more).encode()).hexdigest()[:16]

    def result(self, report=None):
        return super().result(report) | dict(task=TASK)
