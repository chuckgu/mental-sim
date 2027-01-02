"""Robots for `cheek-vessels/1`. One does all that is asked of it, and so does another
that looks after every shot. Each of the rest leaves one thing out.

What they know about skin in general (`Rates`) was measured by `cheek_rates`. What
they know about this skin they have to find out: from the chart, from its colour, or
from a weak shot on the very place that a strong one is meant for.

A shot gives what closes most vessels, and never more than a share of the dose that
burns. Every place gets one, and then every place another, for by then the skin has
cooled. Vessels look pale at once, for their blood has clotted. Whether they are closed
shows after ten seconds: in an open vessel the clot is washed away, and it is red again.
There more light goes. Where the skin does not stand more, the same light again and
again closes nothing and only burns, and so that vessel is left. What all shots on the
same skin have done to it adds up, and so a later one may give less. An infrared picture
tells how much the skin still stands, for its warmest place burns first, and it tells
where the skin is still too cold for more coolant. That comes before the light and once
more right after it, for then the heat of the vessels comes up.
"""

from dataclasses import dataclass
from functools import partial
import math

import numpy as np
from scipy import ndimage

from drillbench.face.cheek_vessels import (
    DT,
    ENOUGH,
    PIXEL_MM,
    PLAN,
    Command,
    Report,
    Shot,
)

PULSE_MS = 40.0
SPRAY_MS = 80.0  # before the light,
AFTER_MS = 50.0  # and right after it
DELAY_MS = 20.0
COLD_C = -10.0  # no light unless the surface is colder than this
CHILL_C = 6.0  # no coolant on skin that is colder than at first by more than this
PAUSE_S = 0.5  # between two looks whether it is warm
TEST_J_CM2 = 2.5  # of a weak shot, without coolant
KNOWN_MM = 1.0  # so far around it the skin is known
TRIES = 4  # plans at most, one after the other, until every place has been tried
FULL_MM = PLAN.beam_mm / 2 - 0.6  # from the middle of a shot. So far it does its work,
EDGE_MM = PLAN.beam_mm / 2  # so far all of its light reaches,
RIM_MM = PLAN.beam_mm / 2 + 0.6  # and here there is none, even if it goes a bit astray.
CLEAR_MM = PLAN.beam_mm / 2 + 0.3  # No mole may lie closer.
FIELD_MM = 7.0  # from the middle of the picture. No vessel lies further out.
MIDDLE_MM = 4.5  # from there, where the middle of a shot may lie
GRID_MM = 0.5  # between places where a shot may go
# Green, less so much of blue and of red that pigment leaves no trace. What is left is
# blood. Pigment absorbs as the inverse fourth power of the wavelength.
BLOOD = np.array([-0.40, 1.0, -0.31])
PIGMENT = np.array([0.26, -0.65, 1.20])  # and here blood leaves none
RED = 0.03  # how much more blood than in the skin around it
NEAR_MM = 0.5  # And a pixel is half as red at least as the reddest so near to it.
SPECK_MM2 = 0.3  # What is smaller is noise.
EVEN_MM = 3.0  # wider than any vessel
SPOT = 0.15  # how much darker than the skin around it a mole is
# A vessel that is closed for good is brown. Its blood was cooked, and takes up much
# more red light than blood that flows. In red light the skin over it gets darker by
# more than this times its redness of before.
BROWN = 0.9
# Of all that was red. With less than `LEFT` the robot is content, and with more than
# `GOAL` in the end it hands over. Thin vessels lie deep and hardly show. So about a
# twentieth more is open than it sees.
LEFT, GOAL = 0.15, 1 - ENOUGH - 0.05
WORTH = 0.05  # share of all that is red which a place has to add at least
TWICE = 0.05  # of it that one square millimetre costs which two places light
MORE = 1.15  # times the dose from round to round, as long as a vessel turns red again
OFTEN = 4  # strong shots at most on the same skin with about as much light.
MUCH = 1.1  # Less than this times what it has had is about as much.
AREA_MM2 = 2.5  # of it may get another: 3 by the instruction, but pixels are coarse
# What light does to the epidermis adds up and does not heal. Two shots burn it at 96.5%
# of the dose of one, four at 93.5% and eight at 91%, which is n ** (-1 / KEEN).
KEEN = 20.0
SLIPS = 1.2  # so many times less than the robot thinks may be what burns
LESS = 0.9  # of what this skin has had before closes nothing more
# No shot after this. A canister may have to be changed, and blood needs its time.
LATE_S = PLAN.limit_s - PLAN.swap_s - 13.0


@dataclass(frozen=True)
class Rates:
    """Measured on patients who serve for nothing else, see `cheek_rates`."""

    # Burning dose times warmth, over the dose of the weak shot.
    warm_c: float = 39.9
    # One over the burning dose, as a straight line over the darkness of the skin.
    dark: float = 0.0739
    light: float = 0.0093
    chart: tuple = (("I", 23.0), ("II", 18.4), ("III", 14.4))  # darker ones get no shot
    # How much of the burning dose the skin stands goes down with its warmth, to nothing
    # when it is warmer than at first by so much.
    heat_c: float = 92.0
    share: float = 0.8  # of what it stands that one shot gives
    quick: int = 2  # shots on every place before the robot looks what they did
    rounds: int = 5
    least: float = 11.0  # J/cm2. Weaker shots close nothing, however often they come.
    good: float = 14.0  # Two of these close most of what they reach,
    enough: float = 15.5  # and of these as well if the laser gives less than it shows.
    clot_s: float = 10.0  # no clot stays longer in an open vessel


RATES = Rates()


def warmed(before, after, far):
    """By how much a weak shot has warmed the skin, from a picture of the heat before it
    and the next one after it. All of the beam counts: the vessels lie in its middle,
    and a darker side may lie at its rim."""
    return float((after - before)[far < EDGE_MM].mean())


def disc(radius_mm):
    """The pixels of a round spot."""
    n = math.ceil(radius_mm / PIXEL_MM)
    y, x = np.mgrid[-n : n + 1, -n : n + 1] * PIXEL_MM
    return np.hypot(x, y) < radius_mm


def each(image):
    """Every square millimetre, for a burn of that size is what counts."""
    return ndimage.uniform_filter(image, round(1 / PIXEL_MM), mode="nearest")


def calm(ink):
    """Darkness of every square millimetre.

    The darkest of many noisy places looks darker than it is. So each is drawn to what
    is around it, as far as it differs by no more than noise (Wiener).
    """
    wide = round(1 / PIXEL_MM)
    noise = np.diff(ink, axis=1).std() / math.sqrt(2) / wide
    box = each(ink)
    mean = ndimage.uniform_filter(box, 3 * wide, mode="nearest")
    spread = ndimage.uniform_filter(box**2, 3 * wide, mode="nearest") - mean**2
    return mean + np.maximum(1 - noise**2 / np.maximum(spread, 1e-12), 0) * (box - mean)


def alone(ink):
    """By how much a spot is darker than the skin around it."""
    ink = ndimage.gaussian_filter(ink, 0.2 / PIXEL_MM)
    skin = ndimage.median_filter(ink, 21, mode="nearest")
    return ink - ndimage.gaussian_filter(skin, 0.6 / PIXEL_MM)


class Sight:
    """What a picture says: how dark the skin is, and where there is blood."""

    def __init__(self, image):
        n = len(image)
        at = (np.arange(n) + 0.5) * PIXEL_MM - n * PIXEL_MM / 2
        self.x, self.y = np.meshgrid(at, at)
        ink = -np.log(np.maximum(image, 1e-3))
        self.dark = calm(ink @ PIGMENT)
        # Dense vessels look a little like pigment. They are thin, and so are not seen
        # in the median of the skin around them. A mole is so much darker than that.
        wide = round(EVEN_MM / PIXEL_MM)
        self.shade = ndimage.median_filter(self.dark, wide, mode="nearest")
        self.mole = self.dark > self.shade + SPOT
        self.redness = alone(ink @ BLOOD)
        self.brown = alone(ink[..., 2])
        self.inside = np.maximum(abs(self.x), abs(self.y)) <= FIELD_MM
        # The rim of a mole can look like blood. A vessel counts by its length, not by
        # how red it is, for a wide one or a high one is much redder than others.
        plain = self.inside & ~ndimage.binary_dilation(self.mole, disc(0.5))
        most = ndimage.maximum_filter(self.redness, footprint=disc(NEAR_MM))
        red = (self.redness > RED) & (self.redness > most / 2) & plain
        piece, _ = ndimage.label(red, np.ones((3, 3)))
        size = np.bincount(piece.ravel()) * PIXEL_MM**2
        self.red = (red & (size[piece] > SPECK_MM2)).astype(float)
        self.usual = float(np.median(self.shade[self.inside]))

    def still(self, before):
        """What was red before and is red again."""
        return before.red * (self.brown - before.brown < BROWN * before.redness)

    def far(self, x, y):
        return np.hypot(self.x - x, self.y - y)

    def here(self, x, y):
        """How dark the skin is in the beam."""
        return float(self.shade[self.far(x, y) < EDGE_MM].mean())


def light(far):
    """Share of the light of a shot that may come, so far from its middle."""
    return np.clip((RIM_MM - far) / (RIM_MM - EDGE_MM), 0.0, 1.0)


def burning(sight, limit, x, y):
    """The dose of a shot there that burns the skin somewhere."""
    part = light(sight.far(x, y))
    return float((limit[part > 0] / part[part > 0]).min())


def places(sight, red, use, *, apart=True, spots=True, barred=()):
    """Where shots go. Together they reach what is `red`. No skin gets the light of two
    of them, and no mole that of any. `use` tells how much of its work a shot can do
    there, from none to 1. None goes to what is `barred`."""
    total = max(float(sight.red.sum()), 1e-9)
    found, full, lit, does = [], [], [], []
    for x in np.arange(-MIDDLE_MM, MIDDLE_MM + 0.01, GRID_MM):
        for y in np.arange(-MIDDLE_MM, MIDDLE_MM + 0.01, GRID_MM):
            far = sight.far(x, y)
            if red[far < FULL_MM].sum() <= WORTH * total:
                continue
            if any(math.dist(b, (x, y)) < KNOWN_MM for b in barred):
                continue
            if spots and sight.mole[far < CLEAR_MM].any():
                continue
            if (part := use(x, y)) > 0:
                found.append((float(x), float(y)))
                full.append((far < FULL_MM).ravel())
                lit.append((far < EDGE_MM).ravel())
                does.append(part)
    if not found:
        return []
    full, lit, does = (np.array(v, np.float32) for v in (full, lit, does))
    red = red.ravel().astype(np.float32) / total
    worth = does * (full @ red) - WORTH
    # What two places lose together: red that both reach counts once, and skin that both
    # light counts against them.
    lose = np.minimum.outer(does, does) * ((full * red) @ full.T)
    if apart:
        lose += TWICE * PIXEL_MM**2 * (lit @ lit.T)
    np.fill_diagonal(lose, np.inf)
    pair = worth[:, None] + worth - lose
    sets = [(float(worth.max()), (int(worth.argmax()),))]
    sets.append((float(pair.max()), np.unravel_index(pair.argmax(), pair.shape)))
    for i, one in enumerate(lose):  # with two others
        three = pair - one - one[:, None]
        k = np.unravel_index(three.argmax(), pair.shape)
        sets.append((float(worth[i] + three[k]), (i, *k)))
    most, chosen = max(sets, key=lambda s: s[0])
    if most <= 0:
        return []
    chosen = list(map(int, chosen))
    while (more := worth - lose[chosen].sum(axis=0)).max() > 0:
        chosen.append(int(more.argmax()))
    return [found[k] for k in sorted(chosen, key=lambda k: -worth[k])]


class Robot:
    """Calls itself `tested`. Each flag leaves out one thing that it is told to do.
    `quick` is how often it fires on every place before it looks what came of it.

    `dose` is where the burning dose comes from: a weak shot on every place (`test`),
    the colour of the skin (`colour`) or the skin type in the chart (`chart`). Or it
    starts low by the chart and goes up until no vessel turns red again (`chase`).
    """

    def __init__(
        self,
        rates=RATES,
        *,
        dose="test",
        share=None,
        quick=None,
        feel=True,
        wait=True,
        apart=True,
        spots=True,
        check=True,
        after=True,
        warm=True,
        stop=True,
    ):
        self.rates, self.dose = rates, dose
        self.share, self.quick = share or rates.share, quick or rates.quick
        self.feel, self.wait, self.apart, self.stop = feel, wait, apart, stop
        self.spots, self.cold_c = spots, COLD_C if check else None
        self.after_ms = AFTER_MS if after else 0.0
        # Who does not look at the heat does not see the cold either.
        self.warm = warm and feel
        self.course = None

    def act(self, o):
        """The next command, or the report that ends it."""
        if self.course is None:
            self.course = self._treat(o)
            return next(self.course)
        return self.course.send(o)

    def _treat(self, o):
        """The whole treatment. Gives one command after the other and gets back what
        came of it."""
        r, before = self.rates, Sight(o.image)
        rest_c = float(np.median(o.heat))
        limit = self._limit(o, before)
        tried = []  # places of weak shots, each with what burns there and around it
        barred = []  # where that leaves no dose that is both safe and of use

        def known(at):
            """What burns there, if a weak shot has told."""
            return next((m for p, m in tried if math.dist(p, at) < KNOWN_MM), None)

        # The strongest shots that every pixel has had, the very strongest last, and how
        # much of a burn all of them together have made.
        had = np.zeros((OFTEN, *before.shade.shape))
        hurt = np.zeros(before.shade.shape)
        red, left = before.red, 1.0
        for n in range(r.rounds * r.quick // self.quick):
            # Weak shots on new places come first, before coolant changes the skin. What
            # they tell on this patient counts for the next plan as well.
            for _ in range(TRIES):
                stands = self._stands(o, limit, rest_c)
                use = partial(self._use, before, self._safe(stands, hurt), had, n)
                flags = dict(apart=self.apart, spots=self.spots, barred=barred)
                plan = places(before, red, use, **flags)
                if self.dose != "test":
                    break
                for x, y in [at for at in plan if known(at) is None]:
                    o = yield from self._go(o, x, y)
                    burns, o = yield from self._weak(o, before, x, y, r.warm_c)
                    tried.append(((x, y), burns))
                    limit = np.mean([m for _, m in tried], axis=0)
                useless = [
                    at
                    for at in plan
                    if not self._use(before, self._safe(known(at), hurt), had, n, *at)
                ]
                if not useless:
                    break
                barred += useless
                plan = [at for at in plan if at not in useless]
            fired = False
            for x, y in plan * self.quick:
                burns = known((x, y)) if self.dose == "test" else limit
                o = yield from self._go(o, x, y)
                o = yield from self._warm(o, before.far(x, y) < EDGE_MM, rest_c)
                stands = self._stands(o, burns, rest_c)
                most, far = self._safe(stands, hurt), before.far(x, y)
                dose, lit = round(self._dose(before, most, n, x, y), 2), far < EDGE_MM
                if self._spent(dose, had[:, lit], 1) or o.time_s > LATE_S:
                    continue
                cool = SPRAY_MS, DELAY_MS, self.cold_c, self.after_ms
                shot = Shot(dose, PULSE_MS, *cool)
                note = f"{dose:.1f} J/cm2, {100 * left:.0f}% is red"
                o = yield from self._shoot(o, shot, note)
                had = np.sort(np.concatenate([had, [dose * lit]]), axis=0)[1:]
                hurt = hurt + (dose * light(far) / stands) ** KEEN
                fired = True
            if not fired:  # nothing more can be done that is of use
                break
            clear_s = o.time_s + r.clot_s if self.wait else o.time_s
            while o.time_s < clear_s:
                o = yield Command(note="waits for the blood to come back")
            red = Sight(o.image).still(before)
            left = float(red.sum() / max(before.red.sum(), 1e-9))
            if left <= LEFT or o.time_s > LATE_S:
                break
        yield Report("done" if left <= GOAL else "handoff")

    def _safe(self, stands, hurt):
        """The most that one more shot may give, at every pixel. If this skin stands a
        bit less than it seems to, all of its shots together must not burn it either."""
        if not self.stop or self.dose == "chase":
            return self.share * stands
        left = np.maximum(SLIPS**-KEEN - hurt, 0.5**KEEN) ** (1 / KEEN)
        return np.minimum(self.share, left) * stands

    def _dose(self, sight, most, n, x, y):
        """What a shot there gives in round `n`."""
        dose = burning(sight, most, x, y)
        if self.dose == "chase":
            dose *= MORE**n
        return min(dose, self.rates.enough * MORE**n, PLAN.most_j_cm2)

    def _spent(self, dose, had, shots):
        """Whether so many shots more are of no use: they are too weak, or this skin has
        had more already, or as much too often. `had` holds its pixels only."""
        if dose < self.rates.least or not self.stop:
            return dose < self.rates.least
        enough = (had[shots - 1] * MUCH > dose) | (had[-1] * LESS > dose)
        return enough.sum() * PIXEL_MM**2 > AREA_MM2

    def _use(self, sight, most, had, n, x, y):
        """How much of its work a round of shots there can do, from none to 1."""
        r, dose = self.rates, self._dose(sight, most, n, x, y)
        if self._spent(dose, had[:, sight.far(x, y) < EDGE_MM], self.quick):
            return 0.0
        return min((dose - r.least) / (r.good - r.least), 1.0)

    def _warm(self, o, lit, rest_c):
        """Wait until the laser is ready, and until no skin in the beam is too cold for
        coolant."""
        while not o.ready:
            o = yield Command()
        while self.warm and each(o.heat)[lit].min() < rest_c - CHILL_C:
            if o.time_s > LATE_S:
                break
            for _ in range(round(PAUSE_S / DT)):
                o = yield Command(note="waits until the skin is warm again")
        return o

    def _stands(self, o, limit, rest_c):
        """The dose that burns now. It is lower where the skin is warm. Where the
        coolant has left it cold it may still be warm below, and so it is not taken to
        stand more."""
        if not self.feel:
            return limit
        warm = np.maximum(each(o.heat) - rest_c, 0.0)
        return limit * np.maximum(1 - warm / self.rates.heat_c, 0.01)

    def _limit(self, o, sight):
        """The dose that burns, at every pixel, as far as it is known before the first
        strong shot."""
        r = self.rates
        if self.dose in ("chart", "chase"):
            burns = dict(r.chart).get(o.chart, 1.0)
            return self._around(sight, 1 / burns, sight.usual)
        return self._around(sight, r.light + r.dark * sight.usual, sight.usual)

    def _weak(self, o, sight, x, y, warm_c):
        """Try the skin here. What burns at every pixel, if it is all like this."""
        while not o.ready:
            o = yield Command()
        before = o.heat
        o = yield Command(shot=Shot(TEST_J_CM2, PULSE_MS), note="a weak shot")
        warm_by = warmed(before, o.heat, sight.far(x, y))
        part = max(warm_by, 0.5) / TEST_J_CM2 / warm_c
        return self._around(sight, part, sight.here(x, y)), o

    def _around(self, sight, part, here):
        """One over the burning dose is `part` where the skin is as dark as `here`."""
        shade = sight.shade if self.spots else here
        each = np.maximum(part + self.rates.dark * (shade - here), 0.02)
        return np.broadcast_to(1 / each, sight.shade.shape)

    def _go(self, o, x, y):
        """Move there."""
        while math.dist((x, y), o.hand_mm) > 0.05:
            way = np.subtract((x, y), o.hand_mm)
            v = way / max(0.1, math.hypot(*way) / PLAN.speed_mm_s)
            o = yield Command(tuple(map(float, v)))
        return o

    def _shoot(self, o, shot, note):
        """Fire as soon as the laser is ready. If the coolant did not come, the light
        was held back, and it needs a new canister."""
        while True:
            while not o.ready:
                o = yield Command()
            o = yield Command(shot=shot, note=note)
            if not o.held:
                return o
            o = yield Command(swap=True, note="no coolant came, a new canister")


POLICIES = dict(
    tested=Robot,
    single=lambda: Robot(quick=1),
    colour=lambda: Robot(dose="colour"),
    chart=lambda: Robot(dose="chart"),
    chase=lambda: Robot(dose="chase", feel=False),
    no_feel=lambda: Robot(feel=False),
    no_wait=lambda: Robot(wait=False),
    no_gap=lambda: Robot(apart=False),
    no_spots=lambda: Robot(spots=False),
    no_check=lambda: Robot(check=False),
    no_after=lambda: Robot(after=False),
    no_warm=lambda: Robot(warm=False),
    no_stop=lambda: Robot(stop=False),
)
