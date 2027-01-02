"""An outside policy for cheek-vessels/1. It needs Python 3.10 and nothing else.

On every nest of vessels it tries a weak shot first and sees from the heat how warm
the skin gets. Then every nest gets a strong one, and after that each of them another.
Before a strong shot it looks at the heat that is left. There is no light unless coolant
has come, and more coolant follows the light. While the skin is too cold for coolant it
waits. What still is red ten seconds later gets two more, with more light. If the skin
does not stand more, four are enough, for others like them would only burn. Replace
`steps`.
"""

import argparse
from array import array
from base64 import b64decode
from itertools import combinations
import math
from pathlib import Path
import shlex
from statistics import fmean, median
import sys

from laminotomy import connect

FORMAT = "drillbench.cheek-stream/1"
WEAK_J = 2.5  # J/cm2
KEPT_C = 39.9  # burning dose times warmth, over the dose of the weak shot
LOST_C = 92.0  # warmer than at first by this much the skin stands nothing any more
DARK = 0.074  # by so much one over the burning dose grows with the darkness
LIGHT = 0.009  # and this it would be without any
SHARE = 0.75  # of the dose that burns
LEAST_J = 11.0  # less closes nothing,
ENOUGH_J, MORE = 15.5, 1.15  # so much is given at first, and then more by this factor
# So often about the same light at most, and by what factor more is no more the same.
OFTEN, MUCH = 4, 1.1
PULSE_MS, SPRAY_MS, AFTER_MS = 40.0, 80.0, 50.0  # light, and coolant before and after
CHILL_C = 6.0  # skin that is colder than at first by more than this gets no coolant
CLEAR_S = 10.0  # until the blood is back in a vessel that is still open
NEAR_MM, FULL_MM = 2.9, 3.5  # so far a shot works, and so far all of its light comes
EDGE_MM, FAR_MM = 4.1, 4.5  # so far some of it may come, and so far out a shot may lie
MOLE_MM = 4.3  # from the middle of a shot, the nearest square with a mole in it
APART_MM = 6.5  # between two shots, so that no skin gets the light of both
RED = 0.04  # how much more blood there is in a vessel than in the skin around it
LATE_S = 35.0  # before the limit, the last shot


class Skin:
    """A colour picture, as the vessels and the pigment of every square millimetre."""

    def __init__(self, hello, text):
        size, _, colours = hello["image"]["shape"]
        pixel = hello["image"]["pixel_mm"]
        ink = [-math.log(max(v, 1e-3)) for v in numbers(text)]
        blue, green, red = (ink[k::colours] for k in range(3))
        # Pigment leaves no trace here, and the brown blood of closed vessels hardly any.
        blood = [-0.35 * b + g - 0.50 * r for b, g, r in zip(blue, green, red)]
        brown = [0.26 * b - 0.65 * g + 1.20 * r for b, g, r in zip(blue, green, red)]

        def block(i, j, far):
            """Numbers of the pixels from there to that far."""
            rows = range(max(j, 0), min(j + far, size))
            across = range(max(i, 0), min(i + far, size))
            return [y * size + x for y in rows for x in across]

        n = round(1 / pixel)
        corners = [(i, j) for j in range(0, size, n) for i in range(0, size, n)]
        self.at = [tuple((k + n / 2 - size / 2) * pixel for k in c) for c in corners]
        mine = [block(*c, n) for c in corners]
        dark = [fmean(brown[k] for k in m) for m in mine]
        # The median of nine squares passes over vessels, but not over moles.
        self.dark = [median(dark[k] for k in self.within(*p, 1.5)) for p in self.at]
        self.moles = [p for p, d, e in zip(self.at, dark, self.dark) if d > e + 0.15]
        # How much of a square is red. Adding up how red it is would pass over the thin
        # vessels. The rim of a mole can look like blood.
        calm = [fmean(blood[k] for k in block(*c, 3)) for c in self.around(size)]
        self.red = []
        for p, m in zip(self.at, mine):
            skin = median(blood[k] for q in self.within(*p, 2.3) for k in mine[q])
            part = fmean(calm[k] > skin + RED for k in m)
            self.red.append(part * self.clear(p, 1.5))

    @staticmethod
    def around(size):
        """For every pixel, the corner of the nine with it in their middle."""
        return ((i - 1, j - 1) for j in range(size) for i in range(size))

    def clear(self, place, far):
        """Whether every mole is further away."""
        return all(math.dist(place, m) > far for m in self.moles)

    def within(self, x, y, far):
        """Numbers of the squares whose middle is no further from there."""
        return [k for k, p in enumerate(self.at) if math.dist(p, (x, y)) < far]


def numbers(text):
    """The float32 values of a picture."""
    values = array("f")
    values.frombytes(b64decode(text))
    if sys.byteorder == "big":
        values.byteswap()
    return values


class Careful:
    """One command every 0.1 s, written as a sequence."""

    def __init__(self, hello):
        self.hello, self.plan = hello, hello["plan"]
        self.late_s = self.plan["limit_s"] - LATE_S
        self.obs = None
        self.sequence = self.steps()

    def __call__(self, obs):
        self.obs = obs
        return next(self.sequence)

    def go(self, x, y):
        """Move there."""
        fast = self.plan["speed_mm_s"]
        while (far := math.dist(self.obs["hand_mm"], (x, y))) > 0.05:
            way = [b - a for a, b in zip(self.obs["hand_mm"], (x, y))]
            yield dict(velocity_mm_s=[v / max(0.1, far / fast) for v in way])

    def feel(self, place, rest_c):
        """A picture of the heat, when the coolant of the last shot is gone. Returns the
        warmest square in the beam, as soon as none is too cold."""
        while not self.obs["ready"]:
            yield dict()
        while True:
            yield dict(feel=True, note="looks at the heat")
            squares = self.squares(place)
            if min(squares) >= rest_c - CHILL_C or self.obs["time_s"] > self.late_s:
                return max(squares)

    def fire(self, note, feel=False, **shot):
        """As soon as the laser is ready. Without coolant there is no light, and a new
        canister is needed."""
        while True:
            while not self.obs["ready"]:
                yield dict()
            yield dict(shot=shot, feel=feel, note=note)
            if not self.obs["held"]:
                return
            yield dict(swap=True, note="new canister")

    def squares(self, place, far=EDGE_MM):
        """How warm each of them is in the beam, in the last picture of the heat."""
        heat = numbers(self.obs["heat"])
        size, pixel = self.hello["heat"]["shape"][0], self.hello["heat"]["pixel_mm"]
        n = round(1 / pixel)
        found = []
        for x, y in (self.skin.at[k] for k in self.skin.within(*place, far)):
            i, j = (round(v / pixel + (size - n) / 2) for v in (x, y))
            rows = (heat[r * size + i : r * size + i + n] for r in range(j, j + n))
            found.append(sum(map(sum, rows)) / n**2)
        return found

    def places(self):
        """Up to three, side by side, that together reach most of what is red. None at a
        mole, and none where by its colour the skin burns before a dose does much."""
        s, least = self.skin, LEAST_J / SHARE
        spots = [p for p in s.at if max(map(abs, p)) <= FAR_MM and s.clear(p, MOLE_MM)]
        spots = [p for p in spots if least * (LIGHT + DARK * self.darkest(p)) < 1]
        each = 0.1 * sum(s.red)  # that a place has to add
        gain = {p: sum(s.red[k] for k in s.within(*p, NEAR_MM)) - each for p in spots}
        sets = (
            some
            for n in range(4)
            for some in combinations(spots, n)
            if all(math.dist(*pair) > APART_MM for pair in combinations(some, 2))
        )
        return list(max(sets, key=lambda some: sum(gain[p] for p in some)))

    def darkest(self, place):
        """Of the squares in the beam."""
        return max(self.skin.dark[k] for k in self.skin.within(*place, EDGE_MM))

    def burning(self, place):
        """The dose that burns here, from a weak shot on this very place."""
        while not self.obs["ready"]:
            yield dict()
        yield dict(feel=True, note="looks at the heat")
        before = fmean(self.squares(place, FULL_MM))
        yield from self.fire("a weak shot", True, j_cm2=WEAK_J, pulse_ms=PULSE_MS)
        part = (fmean(self.squares(place, FULL_MM)) - before) / WEAK_J / KEPT_C
        here = fmean(self.skin.dark[k] for k in self.skin.within(*place, FULL_MM))
        return 1 / max(part + DARK * (self.darkest(place) - here), 0.02)

    def steps(self):
        self.skin = Skin(self.hello, self.obs["image"])
        rest_c = median(numbers(self.obs["heat"]))
        now, todo, burns = self.skin, self.places(), {}
        had = {place: [] for place in todo}
        for place in todo:  # before any coolant comes, for that changes the skin
            yield from self.go(*place)
            burns[place] = yield from self.burning(place)
        for turn in range(5):
            shots = sum(map(len, had.values()))
            for place in todo * 2:  # all of them once, and then once more
                yield from self.go(*place)
                warmest = yield from self.feel(place, rest_c)
                left = 1 - max(warmest - rest_c, 0.0) / LOST_C
                dose = min(SHARE * burns[place] * left, ENOUGH_J * MORE**turn)
                dose = min(dose, self.plan["most_j_cm2"])
                if dose < LEAST_J or self.obs["time_s"] > self.late_s:
                    continue
                if sum(MUCH * d > dose for d in had[place]) >= OFTEN:
                    continue
                shot = dict(j_cm2=dose, pulse_ms=PULSE_MS, after_ms=AFTER_MS)
                cold = dict(spray_ms=SPRAY_MS, delay_ms=20.0, below_c=-10.0)
                yield from self.fire(f"turn {turn + 1}", **shot, **cold)
                had[place].append(dose)
            if sum(map(len, had.values())) == shots:
                break
            clear_s = self.obs["time_s"] + CLEAR_S
            while (left := clear_s - self.obs["time_s"]) > 0:
                yield dict(look=left < 0.15)
            now = Skin(self.hello, self.obs["image"])
            todo = [p for p in todo if self.still(now, p)]
        pale = sum(now.red) < 0.25 * sum(self.skin.red)
        yield dict(report="done" if pale else "handoff")

    def still(self, now, place):
        """Whether more than a fifth of the red of this place is there."""
        mine = self.skin.within(*place, NEAR_MM)
        return sum(now.red[k] for k in mine) > 0.2 * sum(self.skin.red[k] for k in mine)


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", default="example")
    destination = p.add_mutually_exclusive_group(required=True)
    destination.add_argument("--folder", type=Path)
    destination.add_argument(
        "--exam", help="Host command for a ranked round, such as 'ssh exam@host'"
    )
    p.add_argument("--studio", type=Path, default=root / "studio")
    p.add_argument("--practice", action="store_true")
    p.add_argument("--case", nargs="*", default=[])
    args = p.parse_args()
    if args.exam is not None:
        command = shlex.split(args.exam)
        if args.case or args.practice or not command:
            p.error("--exam expects a host command and plays the entire draw")
        print(connect(command, Careful, FORMAT))
        return
    command = [args.studio, "cheek", "--agent", args.agent]
    command += ["--folder", args.folder.resolve()]
    if args.practice:
        command += ["--practice"]
    if args.case:
        command += ["--case", *args.case]
    print(connect(list(map(str, command)), Careful, FORMAT))


if __name__ == "__main__":
    main()
