"""What does it take to cut a lamina that two X-ray pictures have put in its place?

`registration_study` finds every lamina again in two X-ray pictures, and says how far
its inner face is from where the robot then expects it. Here the robot cuts with that
belief. The patient breathes, and arm, marker and bone are those of l4-laminotomy/4.
There is no water. The burr has touched the outer face before, in one place or in nine,
and the thick layers turn until they lie along the inner face that the robot believes.

  0.63, 1.0 …   the thin layers begin so many mm sooner than they would with a plan
                that is right, and the falling force ends the search for the first hole
  … look        instead the burr is taken out after every thin layer, and the lens
                looks from the end opposite to the one that the plan shows to be thin
  … flat        the layers stay level, as in the flat plate of the task

The runs are in `registration-cuts.json`. The four ways and the questions were written
down after the development and before the evaluation.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.embed import GAPS

from . import laminotomy_laminae as laminae
from . import laminotomy_sight as sight
from . import registration_study as registration
from .laminotomy_exam import luck
from .laminotomy_levels import NETS, Bone
from .laminotomy_policy import A, B

FORMAT = "drillbench.laminotomy-placed/1"
SAVED = Path("benchmarks/registration-cuts.json")
BREATH_MM = 1.5
PLAIN, EARLY, SOONER = (0.0, False, True), (0.63, False, False), (1.3, False, False)
SEEN = 0.63, True, True
ASKED = (  # touches and way, twice: is the second any better?
    ((9, *PLAIN), (9, *EARLY)),
    ((1, *EARLY), (9, *EARLY)),
    ((1, *EARLY), (1, *SOONER)),
    ((9, *EARLY), (9, *SEEN)),
)
WORDS = {
    PLAIN: ("평평하게, 계획한 깊이에서", "Level, at the planned depth"),
    EARLY: ("안쪽 면을 따라, 0.63 mm 일찍", "Along the inner face, 0.63 mm early"),
    SOONER: ("안쪽 면을 따라, 1.3 mm 일찍", "Along the inner face, 1.3 mm early"),
    SEEN: (
        "평평하게 0.63 mm 일찍, 층마다 빼고 본다",
        "Level, 0.63 mm early, with a look after every layer",
    ),
}


def places(split):
    """Every measured lamina of a part of the CTs, L3 to L5."""
    found = [
        row
        for scan in json.loads(laminae.source(split).read_text())["scans"]
        for row in scan["windows"]
        if "patch" in row
    ]
    return {
        row["site"]: laminae.square(row, row["site"], k % NETS)
        for k, row in enumerate(found)
    }


class Placed(laminae.Shaped):
    """Layers along the believed inner face. `sooner_mm` is kept for a wrong belief."""

    def __init__(self, bone, place, off, sooner_mm, look, flat=False):
        super().__init__(bone, place, "wary", off)
        slope = self.tilt
        if flat:
            self.tilt, self.steep = 0.0, 1.0
        self.stop = self.thick - laminae.THIN_MM - sooner_mm
        self.deepest = self.thick + sooner_mm + GAPS["ligament"]
        self.eye, self.looks = None, 0
        if look:
            thin = "head" if slope > 0 else "tail"
            lens = sight.LENS[dict(head="tail", tail="head")[thin]]
            self.eye = sight.Lens(bone.machine.world, bone.sample, lens)

    def lay(self, xy, depth):
        """The layers have turned all the way when the thin ones begin."""
        share = min(1.0, depth / self.stop)
        lift = laminae.RADIUS * (1.0 + share * (self.steep - 1.0))
        lean = share * self.tilt * float(xy @ laminae.ALONG)
        return self.surface + lift - depth + lean

    def thin(self, ratio):
        if self.eye is None:
            return (yield from super().thin(ratio))
        ends = B, A
        while self.bottom < self.deepest:
            yield from self.out(5.5, "lift")
            self.looks += 1
            if self.eye(tool=False) >= sight.SEE_MM2:
                self.first = self.bone.reach_mm(), self.bone.opened_mm2
                return
            yield from self.layer(*ends, self.bottom + self.step, self.feed)
            ends = ends[::-1]
        raise ValueError("Never saw a hole")

    def inspect(self, patience=6.0):
        if self.eye is None:
            yield from super().inspect(patience)


def operations(split):
    """Two plain pictures, a whole CT and a near guess."""
    rows = json.loads(registration.saved(split).read_text())["operations"]
    return registration.groups(rows)[split, "two", "plain", "whole", "near"]


def beliefs(rows, split):
    """How far off the robot's belief is, for each lamina, operation and number of
    touches."""
    known = places(split)
    for r in rows:
        if r["reasons"] or not r["right"]:
            continue
        for side, seen in r["laminae"].items():
            site = f"{r['person']}-L{r['level']}-{side}"
            for touches, found in seen.items():
                if found and site in known:
                    off = -found["slope_deg"], found["midway_mm"]
                    yield known[site], r["draw"], int(touches), off


def attempt(place, draw, touches, off, sooner_mm, look, flat):
    at = laminae.PHASES[draw % 2]
    row = dict(asdict(place), draw=draw, touches=touches, sooner_mm=sooner_mm)
    row.update(look=look, flat=flat)
    row.update(off_deg=round(off[0], 2), off_mm=round(off[1], 3))
    bone = Bone(place, BREATH_MM, at)
    robot = Placed(bone, place, off, sooner_mm, look, flat)
    try:
        return dict(row, **laminae.play(bone, robot), looks=robot.looks)
    except ValueError as fault:
        return dict(row, failed=str(fault), first_mm=round(bone.reach_mm(), 3))


def parse(text):
    """Such as "1.0", "1.0 look" or "0 flat"."""
    sooner, *more = text.split()
    if set(more) - {"look", "flat"}:
        raise ValueError(text)
    return float(sooner), "look" in more, "flat" in more


def table(rows, english=False):
    """Runs that were at the height of the dura before the robot knew of a hole, after
    one touch and after nine, and the usual time."""
    lines, ways = [], {setting(r)[1:] for r in rows}
    for way in [w for w in WORDS if w in ways] + sorted(ways - WORDS.keys()):
        words, times = [WORDS[way][english] if way in WORDS else str(way)], []
        for touches in (1, 9):
            some = [r for r in rows if setting(r) == (touches, *way)]
            deep = sum(r["first_mm"] >= laminae.DURA_MM for r in some)
            words.append(f"{deep}/{len(some)}")
            times += [r["time_s"] for r in some if "failed" not in r]
        lines.append("|" + "|".join([*words, f"{np.median(times):.0f}"]) + "|")
    return "\n".join(lines)


def setting(row):
    return row["touches"], row["sooner_mm"], row["look"], row["flat"]


def compare(rows, first, second):
    """Runs at the height of the dura under two settings, and how likely chance alone is
    so far apart. Both sides of one vertebra share their pictures and count together."""
    operations = sorted({(r["site"][:-2], r["draw"]) for r in rows})
    hits = []
    for one in (first, second):
        mine = [r for r in rows if setting(r) == one]
        deep = [r for r in mine if r["first_mm"] >= laminae.DURA_MM]
        hit = [(r["site"][:-2], r["draw"]) for r in deep]
        hits.append([hit.count(o) for o in operations])
    return sum(hits[0]), sum(hits[1]), luck(*hits)


def answers(rows):
    """To the four questions, with what Holm adds for asking so many at once."""
    found = [compare(rows, *one) for one in ASKED]
    most = 0.0
    for left, k in enumerate(sorted(range(len(found)), key=lambda k: found[k][2])):
        most = max(most, min(1.0, (len(found) - left) * found[k][2]))
        found[k] = *found[k], most
    return found


def saved(split, path=SAVED):
    """Every run of the finished study."""
    body = json.loads(path.read_text())
    if body["format"] != FORMAT:
        raise ValueError(f"{path} holds something else")
    rows = [dict(zip(body["columns"], r, strict=True)) for r in body[split]]
    return [{k: v for k, v in r.items() if v is not None} for r in rows]


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("split", choices=laminae.TRIED)
    p.add_argument("out", type=Path, help="where to write the runs")
    p.add_argument("--ways", nargs="+", type=parse, help='such as 0.63 1.0 "1.0 look"')
    p.add_argument("--touches", nargs="+", type=int, default=[1, 9])
    p.add_argument("--draws", type=int, default=9)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = [
        (*belief, *way)
        for belief in beliefs(operations(args.split), args.split)
        for way in args.ways
        if belief[1] < args.draws and belief[2] in args.touches
    ]
    with args.out.open("w") as out, ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn")
    ) as pool:
        for done in as_completed([pool.submit(attempt, *job) for job in jobs]):
            out.write(json.dumps(done.result()) + "\n")
            out.flush()
    print(table([json.loads(x) for x in args.out.read_text().splitlines()]))


if __name__ == "__main__":
    main()
