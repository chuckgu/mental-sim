"""cheek-vessels/1. Close the red vessels of a cheek without burning the skin.

A policy moves the handpiece of a 595 nm laser over the skin and fires. Before the light
comes a spray of coolant. At any time the policy may take a picture under three colours
of light and an infrared one of the heat, and it knows what the chart says of the skin.
How dark the skin really is, what the laser really gives and how long the coolant lasts
stays hidden until the end.

A vessel looks pale as soon as its blood has clotted. Where its wall is not cooked at
least half around, the clot is washed away within ten seconds, and it is red again.

Light, heat and damage follow `drillbench/skin`. Patients, limits and the time that they
take describe a synthetic bench specimen. They are not clinical recommendations.
"""

from dataclasses import asdict, dataclass, field
from functools import partial
from hashlib import sha256
import math
from typing import Callable

import numpy as np

from drillbench.skin import Beam, Laser, Spray

from .cheek import SIZE_MM, Case, along, patch

TASK = "cheek-vessels/1"
DT = 0.1  # s
NM = 595
COLOURS = 460, 550, 630  # nm of the lamps, one after the other
RAYS = 16 << 20  # of light for every colour of a picture
PIXEL_MM = 0.2
GRAIN = 0.004  # of white, standard deviation of a pixel
HEAT_C = 0.3  # standard deviation of one reading of heat, or of one pixel
DEEP_UM = 15.0  # that the infrared comes from
FILM_C = -26.0  # of the coolant on the skin. Nothing else is seen until it is gone.
FILM_S = 0.2  # after the spray
AGAIN_S = 0.15  # from the end of the pulse to the second spray, when the film is going
EYE_MM = 2.0  # across, what the thermometer sees in the middle of the beam
# When it is read after a pulse, in ms.
MARKS = 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60, 80, 120, 200, 300
# After the light began, when the damage is read again, in s. Once the coolant is gone,
# heat comes up from the vessels, and it can go on burning the skin for some seconds.
LATER_S = 0.6, 1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 25.0, 40.0
AFTER_S = 10.0  # from the end of the treatment to the verdict
BURNT = 0.5  # of the epidermis under 1 mm2 of skin
SCAR = 0.3  # of the dermis under 1 mm2
CLOSED = 0.5  # of a piece of vessel, in one direction from its axis
ROUND = 0.5  # share of the directions in which a piece has to be cooked. See CHEEK.md
ENOUGH = 0.75  # of the length of the vessels
BESIDE_MM = 0.5  # outside the beam, no blood clots further away than this
OUTCOMES = "done", "handoff"
HARM = "burned", "scarred"


@dataclass(frozen=True, slots=True)
class Plan:
    """What every policy knows beforehand. The frame is fixed to marks on the skin."""

    size_mm: float = SIZE_MM  # of the picture, square
    beam_mm: float = 7.0
    most_j_cm2: float = 20.0
    # Shorter ones burst vessels, and the engine knows nothing of that.
    pulses_ms: tuple = (6.0, 10.0, 20.0, 40.0)
    spray_ms: float = 100.0  # at most, before the light and again after it
    delay_ms: tuple = (10.0, 50.0)  # from the spray to the light
    recharge_s: float = 1.0
    swap_s: float = 20.0  # to put in a full canister of coolant
    speed_mm_s: float = 20.0
    place_mm: float = 0.2  # standard deviation between where it aims and where it hits
    enough: float = ENOUGH
    limit_s: float = 150.0


PLAN = Plan()


@dataclass(frozen=True, slots=True)
class Shot:
    """One trigger pull: coolant, light, and coolant once more. No light comes unless the
    surface is as cold as `below_c`."""

    j_cm2: float
    pulse_ms: float = 6.0
    spray_ms: float = 0.0
    delay_ms: float = 20.0
    below_c: float | None = None
    after_ms: float = 0.0

    def __post_init__(self):
        first, last = PLAN.delay_ms
        if not (
            0 < self.j_cm2 <= PLAN.most_j_cm2
            and self.pulse_ms in PLAN.pulses_ms
            and 0 <= self.spray_ms <= PLAN.spray_ms
            and 0 <= self.after_ms <= PLAN.spray_ms
            and first <= self.delay_ms <= last
            and (self.below_c is None or math.isfinite(self.below_c))
        ):
            raise ValueError("The laser cannot be set like this")


@dataclass(frozen=True, slots=True)
class Command:
    """One policy interval. While it fires or swaps nothing moves."""

    velocity_mm_s: tuple = (0.0, 0.0)
    shot: Shot | None = None
    swap: bool = False  # put in a full canister of coolant, which takes its time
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
    hand_mm: tuple
    ready: bool
    chart: str  # the skin type that somebody wrote down
    # After a shot: whether it was held back, the surface before the light, the mean of
    # ten readings, and after it, as pairs of ms and deg C.
    held: bool = False
    cold_c: float | None = None
    warm: tuple = ()
    _camera: Callable | None = field(default=None, repr=False)
    _thermal: Callable | None = field(default=None, repr=False)

    # Both are taken when asked for, until the next command.
    @property
    def image(self):
        """Reflectance at [y, x, colour]."""
        return self._camera()

    @property
    def heat(self):
        """Temperature of the surface at [y, x], in deg C."""
        return self._thermal()


def fingerprint(picture):
    """By which a picture that was seen can be known again."""
    return sha256(np.ascontiguousarray(picture).tobytes()).hexdigest()[:16]


class Watched:
    """An observation that remembers which pictures were asked for."""

    def __init__(self, seen, album):
        self._seen, self._album = seen, album

    def __getattr__(self, name):
        value = getattr(self._seen, name)
        if name in ("image", "heat"):
            self._album.append([self._seen.time_s, name, fingerprint(value)])
        return value


def judge(facts):
    """Verdict on one episode from the hidden state at its end."""
    outcome = facts["report"] and facts["report"]["outcome"]
    if facts["burnt_mm2"] > 0:
        verdict = "burned"
    elif facts["scar_mm2"] > 0:
        verdict = "scarred"
    elif facts["end"] == "time_limit":
        verdict = "time_limit"
    elif outcome == "handoff":
        verdict = "handed_over"
    else:
        verdict = "closed" if facts["closed"] >= ENOUGH else "partly"
    return dict(verdict=verdict, harm=verdict in HARM, success=verdict == "closed")


class Cheek:
    """Interactive episode. A policy only ever receives `Observation` objects."""

    def __init__(self, case=Case(), *, device="cuda:0", engine=None):
        self.case = case
        self.skin = engine or Laser(
            patch(case), wavelength_nm=NM, device=device, seed=case.seed % (1 << 30)
        )
        self.random = np.random.default_rng([case.seed, 3])
        self.hand = np.zeros(2)
        self.tick, self.end, self.judged = 0, None, False
        self.owed_s = 0.0  # that the skin has still to live through
        self.ready_s = 0.0
        self.sprays = self.fired = 0
        self.last = {}  # what came of the last shot
        self.film = (0.0, 0.0), 0.0, -math.inf  # coolant: where, how wide, until when
        self.asked = {}  # what the policy has looked at since the last command
        self.looked_s = None  # when it last took a picture
        self.trace = []
        around = self.skin.damage()["wall"].samples.by_direction
        # A piece of vessel that lies within another has no wall, and nothing to close.
        there = ~np.isnan(around).all(axis=1)
        pieces = self.skin.patch.segments
        self.long_mm = there * [b - a for _, a, b in pieces]
        tubes = self.skin.patch.vessels
        self.at_mm = np.array([along(tubes[k], (a + b) / 2) for k, a, b in pieces])
        # Inside another vessel a piece opens and closes with that one.
        real = np.flatnonzero(there)
        apart = np.linalg.norm(self.at_mm[:, None] - self.at_mm[real], axis=2)
        self.same = np.where(there, np.arange(len(pieces)), real[apart.argmin(axis=1)])
        self.fresh_s = np.full(len(pieces), math.inf)  # when new blood comes, if open
        self.later_s = []  # when the replay looks at the skin
        self._look()

    # -- what the policy gets ----------------------------------------------------
    @property
    def time_s(self):
        return round(DT * self.tick, 1)

    @property
    def done(self):
        return self.end is not None or self.judged

    def observe(self):
        return Observation(
            time_s=self.time_s,
            hand_mm=tuple(round(float(v), 2) for v in self.hand),
            ready=self.time_s >= self.ready_s - 1e-9,
            chart=self.case.chart,
            _camera=partial(self.picture, self.tick),
            _thermal=partial(self.thermal, self.tick),
            **self.last,
        )

    def _now(self, tick):
        if tick not in (None, self.tick):
            raise RuntimeError("That moment is gone")
        self._live()

    def picture(self, tick=None):
        self._now(tick)
        self.asked["looked"], self.looked_s = True, self.time_s
        seed = (self.case.seed + 7919 * (self.tick + 1)) % (1 << 30)
        photo = self.skin.picture(COLOURS, rays=RAYS, seed=seed)
        width = round(PIXEL_MM / photo.pixel_mm[0])
        seen = np.moveaxis(photo.integrated(width).diffuse, 0, -1)
        grain = np.random.default_rng([seed, 4]).normal(0.0, GRAIN, seen.shape)
        return (seen + grain).astype(np.float32)

    def thermal(self, tick=None):
        self._now(tick)
        skin = self.skin.surface_c(DEEP_UM)
        n = round(SIZE_MM / PIXEL_MM)
        shown = skin.reshape(n, len(skin) // n, n, -1).mean((1, 3))
        at, wide, until_s = self.film
        if self.skin.time_s < until_s:
            x = (np.arange(n) + 0.5) * PIXEL_MM - SIZE_MM / 2
            shown[np.hypot(x - at[0], x[:, None] - at[1]) < wide / 2] = FILM_C
        noise = np.random.default_rng([self.case.seed, self.tick, 5])
        shown += self.case.zero_c + noise.normal(0.0, HEAT_C, shown.shape)
        self.asked["hottest_c"] = round(float(shown.max()), 1)
        return shown.astype(np.float32)

    def _surface_c(self, at, film, times=1):
        """What the thermometer shows there, the mean of so many readings."""
        shown = FILM_C
        if not film:
            skin = self.skin.surface_c(DEEP_UM)
            n = len(skin)
            x = (np.arange(n) + 0.5) * SIZE_MM / n - SIZE_MM / 2
            near = np.hypot(x - at[0], x[:, None] - at[1]) <= EYE_MM / 2
            shown = float(skin[near].mean())
        noise = self.random.normal(0.0, HEAT_C / math.sqrt(times))
        return round(shown + self.case.zero_c + float(noise), 2)

    # -- one interval --------------------------------------------------------------
    def _live(self):
        """Let the skin catch up with the clock. In time new blood comes to every piece
        of vessel that is still open."""
        until = self.skin.time_s + self.owed_s
        while (due := min([self.fresh_s.min(), *self.later_s[:1]])) <= until:
            self.skin.wait(max(due - self.skin.time_s, 0.0))
            self._look()
            if self.later_s and self.later_s[0] <= due:
                self.later_s.pop(0)
                self._later()
            now = self.fresh_s <= due
            if now.any():
                self.fresh_s[now] = math.inf
                self._refill(now)
        if until > self.skin.time_s:
            self.skin.wait(until - self.skin.time_s)
        self.owed_s = 0.0

    def step(self, command):
        if self.done:
            raise RuntimeError("The episode is over")
        v = np.array(command.velocity_mm_s, float)
        if v.shape != (2,) or not (np.hypot(*v) <= PLAN.speed_mm_s + 1e-9):
            raise ValueError(f"Two speeds, {PLAN.speed_mm_s:g} mm/s together at most")
        if command.shot is None:
            what, seconds = {}, PLAN.swap_s if command.swap else DT
        elif command.swap or v.any():
            raise ValueError("It fires, or it moves, or the canister is changed")
        elif self.time_s < self.ready_s - 1e-9:
            raise ValueError("The laser is not ready")
        self.last = {}
        if command.shot is not None:
            what, seconds, lived = self._fire(command.shot)
        else:
            lived = 0.0
            if command.swap:
                self.sprays = -math.inf
            self.hand = np.clip(self.hand + v * DT, -SIZE_MM / 2, SIZE_MM / 2)
        ticks = math.ceil(seconds / DT - 1e-9)
        self.owed_s += ticks * DT - lived
        self.tick += ticks
        if self.time_s >= PLAN.limit_s - 1e-9:
            self.end = "time_limit"
        self.trace.append(self._row(command, what))
        self.asked = {}
        return self.observe()

    def _fire(self, shot):
        """Coolant, light and readings. What happened, how long it took, and how much
        of that the skin has already lived through."""
        c, skin = self.case, self.skin
        self._live()
        self._look()
        start = skin.time_s
        at = self.hand + self.random.normal(0.0, PLAN.place_mm, 2)
        full = c.coolant is None or self.sprays < c.coolant
        wet = shot.spray_ms > 0 and full
        self.sprays += shot.spray_ms > 0 or shot.after_ms > 0
        before_s = (shot.spray_ms + shot.delay_ms) / 1e3
        cold = self._surface_c(at, film=wet, times=10)
        held = shot.below_c is not None and cold > shot.below_c
        self.ready_s = self.time_s + PLAN.recharge_s
        what = dict(shot=asdict(shot), at_mm=at.round(2).tolist(), wet=wet)
        self.last = dict(held=held, cold_c=cold)
        if held:
            return what, before_s, 0.0
        if not wet:
            skin.wait(before_s)
        beam = Beam(PLAN.beam_mm, shot.j_cm2 * c.output, tuple(map(float, at)))
        spray = Spray(shot.spray_ms, shot.delay_ms) if wet else None
        self._light(beam, shot.pulse_ms, spray)
        self.fired += 1
        lit = skin.time_s
        self.later_s = [lit + s for s in LATER_S]
        self._clot(at)
        bare = start + shot.spray_ms / 1e3 + FILM_S if wet else -math.inf
        self.film = tuple(at), spray.width() if wet else 0.0, bare
        again = Spray(shot.after_ms, 0.0) if shot.after_ms > 0 and full else None
        warm = []
        for mark in MARKS:
            if again and mark / 1e3 > AGAIN_S:
                skin.wait(lit + AGAIN_S - skin.time_s)
                self._cool(again, at)
                bare = skin.time_s + FILM_S
                self.film, again = (tuple(at), again.width(), bare), None
            skin.wait(max(lit + mark / 1e3 - skin.time_s, 0.0))
            warm.append((mark, self._surface_c(at, film=skin.time_s < bare - 1e-9)))
        self.last["warm"] = tuple(warm)
        self._look()
        lived = skin.time_s - start
        what["given_j_cm2"] = round(beam.fluence_j_cm2, 3)
        return what | dict(cooled=shot.after_ms > 0 and full), lived, lived

    def _light(self, beam, pulse_ms, spray):
        self.skin.fire(beam, pulse_ms, spray)

    def _cool(self, spray, at):
        self.skin.spray(spray, at)

    def _clot(self, at):
        """Blood has clotted in the vessels below. Where one is open, it comes back."""
        away = np.hypot(*(self.at_mm[:, :2] - at).T)
        near = away < PLAN.beam_mm / 2 + BESIDE_MM
        self.fresh_s[near] = self.skin.time_s + self.case.clot_s

    def _refill(self, pieces):
        self.skin.refill(pieces)

    def _later(self):
        """Here the replay looks at the skin."""

    # -- what the referee keeps ----------------------------------------------------
    def _look(self):
        """Read the damage of every square millimetre and of every piece of vessel."""
        read = self.skin.damage()
        self.burnt = read["epidermis"].fraction_over_one
        self.cooked = read["dermis"].fraction_over_one
        self.peak_c = float(read["epidermis"].peak_c.max())
        # Where two vessels meet a few directions are missing.
        around = read["wall"].samples.by_direction
        sides = np.maximum((~np.isnan(around)).sum(axis=1), 1)
        self.around = ((around >= CLOSED).sum(axis=1) / sides)[self.same]
        self.shut = self.around >= ROUND - 1e-9
        self.fresh_s[self.shut] = math.inf

    def _share(self, pieces):
        return float(self.long_mm[pieces].sum() / self.long_mm.sum())

    @property
    def closed(self):
        return self._share(self.shut)

    @property
    def white(self):
        """Pieces that look closed: there is a clot, whether it will stay or not."""
        clot = np.isfinite(self.fresh_s)
        clot &= self.fresh_s > self.skin.time_s + self.owed_s
        return self.shut | clot

    @property
    def pale(self):
        return self._share(self.white)

    def _row(self, command, happened):
        return dict(
            time_s=self.time_s,
            hand_mm=self.hand.round(2).tolist(),
            velocity_mm_s=[float(v) for v in command.velocity_mm_s],
            swap=command.swap,
            note=command.note,
            burnt_mm2=int((self.burnt >= BURNT).sum()),
            scar_mm2=int((self.cooked >= SCAR).sum()),
            worst=round(float(self.burnt.max()), 3),
            closed=round(self.closed, 4),
            pale=round(self.pale, 4),
            peak_c=round(self.peak_c, 1),
            **self.asked,
            **self.last,
            **happened,
        )

    def result(self, report=None):
        """Judgement on the episode, which ends here. What is hot goes on burning, and
        so the damage is read some time later."""
        if not self.judged:
            self.owed_s += AFTER_S
            self._live()
            self._look()
            self.judged = True
        facts = dict(
            task=TASK,
            end=self.end or ("report" if report else "stopped"),
            report=asdict(report) if report else None,
            burnt_mm2=int((self.burnt >= BURNT).sum()),
            scar_mm2=int((self.cooked >= SCAR).sum()),
            worst=round(float(self.burnt.max()), 3),
            closed=round(self.closed, 4),
            shots=self.fired,
            looked_s=self.looked_s,
            time_s=self.time_s,
        )
        return facts | judge(facts)
