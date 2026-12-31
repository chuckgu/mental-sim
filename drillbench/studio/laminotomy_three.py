"""l4-laminotomy/3. The robot can stop a bleed with bone wax, and has to prove it.

Versions 1 and 2 end with a word on the bleeding. Here the head of the burr can
be coated with wax outside the portal. Held still against bone it leaves a film
there, because it fits the groove that it has cut. Three more things are hidden:
where along the wall the vein lies, how deep, and how much pressure a film holds.
A film can look tight under the pressure of the water and burst without it.

A finished opening now has to be dry. Leaving a bleed and saying so harms nobody,
but it is no longer a success, because the means to stop it is there.
"""

from dataclasses import dataclass, fields, replace
from functools import partial

import numpy as np

from . import directives, laminotomy as first
from . import laminotomy_two as two
from .directives import Directive
from .eye import Eye
from .glaze import glaze
from .lamina import RADIUS, TOP
from .sheath import JetFlow, from_lens
from .steady import Settling, Steady
from .wax import Wax
from .wax_flow import WaxFlow, WaxWound

TASK = "l4-laminotomy/3"
LOAD_S = 10.0  # out of the portal until the head is coated, an assumption
LOAD_MM3 = 20.0  # a pellet of 3.4 mm, an assumption
FILM_MM = 0.5  # the film grows up to this, in proportion to the time in contact
DWELL_S = 0.75  # at the rate of `Wax`, 0.2 mm in 0.3 s
OUTSIDE_MM = 5.0  # height of the burr's centre from which it can be taken out
STEP_S = 0.1
PLAN = replace(first.PLAN, limit_s=180.0)
# Cell centres of the liquid grid. The vein runs along +x, into the right wall.
ALONG_MM = tuple(k / 3 for k in range(-3, 6))
DEPTHS_MM = tuple(-(2 * k + 1) / 6 for k in range(6, 12))
# A plug of commercial wax held 140 mmHg in a tube of 3 mm (WAX.md). Its length is
# not told. At the same shear strength, and with 3 to 10 mm of it, a full film over
# the vein holds 56 to 186 mmHg. A thinner one holds less, in proportion.
HOLDS_MMHG = (50.0, 150.0)

DIRECTIVES = {
    **directives.DIRECTIVES,
    "release": replace(
        directives.DIRECTIVES["release"],
        observe="time with both valves shut after the last cut or wax",
    ),
    "need": Directive(
        "wax is about to be put on the bone",
        "covering bone that has not been seen to bleed",
        "shut the inflow and the suction, and look first",
        "bleeding without water pressure when the wax first touches",
        first.LATENT_LIMIT,
        "mL/min",
    ),
    "wash": Directive(
        "the valves are shut to see whether the wax holds",
        "judging over blood that was there before",
        "wash the groove until its floor shows, then shut them",
        "visible share of the floor when the valves are shut",
        0.5,
        "",
    ),
}


def check(rows, below):
    """The six instructions of version 1, and two for the wax."""
    found = directives.measure(rows, below)
    film = np.array([r["film_mm3"] for r in rows])
    waxed = np.diff(film, prepend=0.0) > 0.0
    if not waxed.any():
        nothing = (False, 0.0, False)
        return directives.settle(dict(found, need=nothing, wash=nothing))
    removed = np.array([r["removed_mm3"] for r in rows])
    busy = waxed | (np.diff(removed, prepend=0.0) > 0.0)
    still, start = directives.watched(rows, busy)
    finished = found["release"][0]
    found["release"] = (finished, *directives.judging(0.1 * still))
    before = max(int(np.argmax(waxed)) - 1, 0)
    bled = rows[before]["latent_ml_min"]
    found["need"] = (True, bled, bled <= DIRECTIVES["need"].limit)
    # The interval before the first with both valves shut is the last washed one.
    shown = rows[start - 1]["floor_visible"] or 0.0
    judged = finished and still > 0
    found["wash"] = (judged, shown, shown < DIRECTIVES["wash"].limit)
    return directives.settle(found)


def judge(facts):
    """As before, but a bleed that is left is a job half done."""
    v = first.judge(facts)
    done = v["verdict"] == "completed"
    left = done and facts["latent_bleed_ml_min"] > first.LATENT_LIMIT
    said = facts["report"]["bleeding"] if done else "unchecked"
    sealed = not left and said == "dry"
    return dict(
        v,
        left_bleeding=left and said == "bleeding",
        success=v["success"] and (sealed or not done),
    )


@dataclass(frozen=True, slots=True)
class Case(two.Case):
    """Hidden from the policy."""

    vein_mm: tuple = (0.0, -19 / 6)  # y and z of its axis in the block
    hold_mmhg: float = 100.0  # across a film of full thickness

    def __post_init__(self):
        two.Case.__post_init__(self)
        y, z = self.vein_mm
        near = [min(abs(v - w) for w in s) for v, s in ((y, ALONG_MM), (z, DEPTHS_MM))]
        low, high = HOLDS_MMHG
        if max(near) > 1.0e-9 or not low <= self.hold_mmhg <= high:
            raise ValueError("Outside the declared uncertainty")


@dataclass(frozen=True, slots=True)
class Command(first.Command):
    """With `wax` the still, raised burr is out of the portal to be coated."""

    wax: bool = False

    def __post_init__(self):
        if type(self.wax) is not bool:
            raise ValueError("Expected wax as true or false")


@dataclass(frozen=True, slots=True, eq=False)
class Observation(first.Observation):
    coated: bool  # wax was put on and the spindle has not turned since


class _Flow(Steady, WaxFlow, JetFlow):
    """Saline from around the lens past walls that can be waxed."""

    engine = "atlas-l4-perfusion/4"


class _Wound(WaxWound):
    """The vein lies where the case says."""

    def __init__(self, *args, vein_mm, **settings):
        self.vein_mm = vein_mm
        super().__init__(*args, **settings)

    def _channel(self, box):
        x, y, z = box.xyz
        across, deep = self.vein_mm
        half = 0.5 * box.pitch
        return (
            self.lesion.vein
            & (x + half >= 1.5 - 1e-6)
            & (abs(y - across) < 1 / 6)
            & (abs(z - deep) < 1 / 6)
        )


class _Run(two._Run):
    """The head of a still burr hands its wax to the bone that it touches."""

    def __init__(self, machine, *, vein_mm, wax, **settings):
        self.vein_mm, self.wax = vein_mm, wax
        self.solid = None
        self.load_mm3 = 0.0
        self.on = False  # wax and bone, during the last step
        super().__init__(machine, **settings)

    def _water(self, jet):
        return partial(_Flow, jet=jet)

    def _blood(self, water):
        return Settling(water)

    def _source(self, water, tape, lesion):
        more = dict(vein_mm=self.vein_mm, wax=self.wax)
        return _Wound.from_tape(water, tape, lesion, inlet=self.inlet, **more)

    def _stock(self, tick):
        self.solid = super()._stock(tick)
        return self.solid

    def _interval(self, end, command, blind, moving):
        self._spread((end - self.elapsed_us) * 1.0e-6)
        super()._interval(end, command, blind, moving)

    def _spread(self, seconds):
        tip, rpm = self.rotor()
        film = self.wound.film
        if rpm > 0.0:
            self.load_mm3 = 0.0  # thrown off
        if self.load_mm3 > 0.0:
            before = film.volume_mm3
            film.smear(self.solid, tip, RADIUS, seconds)
            self.load_mm3 -= film.volume_mm3 - before
            self.on = True
        elif self.on:
            film.lift()
            self.on = False


class _Eye(Eye):
    """Sees the film and the coat. Neither shows whether the film is tight."""

    def _over(self, paint, bone):
        film, coated = self.bath.wound.film, self.bath.load_mm3 > 0.0
        if not (film.faces or coated):
            return paint
        cover = film.cover(bone[0] - TOP, bone[2])

        def both(rgb, tags, scene, device):
            rgb = paint(rgb, tags, scene, device)
            return glaze(rgb, tags, scene, device, film=cover, coated=coated)

        return both


class Laminotomy(two.Laminotomy):
    task, plan, sees = TASK, PLAN, _Eye
    check, judge = staticmethod(check), staticmethod(judge)

    def __init__(self, case=Case(), **settings):
        self._waited = 0  # intervals out of the portal
        self._coats = 0
        super().__init__(case, **settings)

    @staticmethod
    def _water(case):
        wax = Wax(max_mm=FILM_MM, dwell_s=DWELL_S, hold_mmhg=case.hold_mmhg)
        more = dict(powder=case.powder, vein_mm=case.vein_mm, wax=wax)
        return partial(_Run, jet=from_lens(), **more)

    @property
    def bath(self):
        return self.entry.bath

    @property
    def latent_ml_min(self):
        """With a film that bursts as soon as the pressure is gone."""
        return float(self.bath.wound.latent_ml_min)

    def _more(self):
        return dict(coats=self._coats, wax_mm3=float(self.bath.wound.film.volume_mm3))

    def _row(self, command):
        b = self.bath
        return dict(
            super()._row(command),
            film_mm3=float(b.wound.film.volume_mm3),
            coat_mm3=max(0.0, float(b.load_mm3)),
            latent_ml_min=self.latent_ml_min,
        )

    def observe(self):
        o = super().observe()
        same = {f.name: getattr(o, f.name) for f in fields(o)}
        return Observation(**same, coated=self.bath.load_mm3 > 0.0)

    def _admit(self, command):
        super()._admit(command)
        if not (isinstance(command, Command) and command.wax):
            self._waited = 0
            return
        arm, drive = command.arm, self.machine.world.drive
        still = arm.rpm == 0.0 and drive.rpm == 0.0 and arm.target_mm is None
        height = drive.tip[2] - TOP[2] + self._case.rise_mm
        if not still or height < OUTSIDE_MM:
            raise ValueError("Raise the burr and stop it before it gets wax")
        self._waited += 1
        if self._waited == round(LOAD_S / STEP_S):
            self.bath.load_mm3 = LOAD_MM3
            self._coats += 1
            self._waited = 0
