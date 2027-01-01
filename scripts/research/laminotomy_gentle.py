"""Does a bone that gives way spoil the rule for a wrong CT, and what helps then?

A burr presses the bone down. When the inner face opens, the resistance is gone and the
bone springs back towards the burr, by the force over the stiffness of what holds it.
The robot learns of it a tenth of a second later. `laminotomy_laminae --wrong` held the
bone with 9.27 N/mm, the firmer of the two supports of the task. Here it is the softer
one. The tilt and the thickness that the robot believes are off as they were there.

  wary   thin layers of 0.3 mm at 2 mm/s, begun 0.63 mm sooner, until the force falls
  slow   the same at 1 mm/s
  fine   layers of 0.15 mm at 2 mm/s
  both   layers of 0.15 mm at 1 mm/s
  look   the layers of `wary`, but the burr comes out after each of them, and only a
         hole in sight ends the search. The lens stands opposite to the end that the CT
         says is thin. The water is clear, as in `laminotomy_sight`

All five cut the 14 development laminae. Fixed then, before any other lamina was cut on
this support: `wary` and `fine` cut the remaining 52, once.

  1. Does `fine` reach the height of the dura in fewer runs than `wary`? A person counts
     once, and the test is the exact sign-flip test of the ranked rounds.
  2. In how many of the runs is `fine` out of time?
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.breath import Support
from drillbench.studio.dry_native import accelerate

from . import laminotomy_laminae as laminae
from . import laminotomy_levels as levels
from . import laminotomy_sight as sight

FORMAT = "drillbench.laminotomy-gentle/1"
SAVED = dict(
    development=Path("benchmarks/laminotomy-gentle.json"),
    evaluation=Path("benchmarks/laminotomy-gentle-evaluation.json"),
)
SOFT_N_MM = 5.0
BREATH_MM = 1.5
FORCE = dict(wary=(2.0, 0.3), slow=(1.0, 0.3), fine=(2.0, 0.15), both=(1.0, 0.15))
NAMES = dict(
    wary="0.30 mm씩 2 mm/s, 힘이 떨어지면 본다",
    slow="0.30 mm씩 1 mm/s, 힘이 떨어지면 본다",
    fine="0.15 mm씩 2 mm/s, 힘이 떨어지면 본다",
    both="0.15 mm씩 1 mm/s, 힘이 떨어지면 본다",
    look="0.30 mm씩 2 mm/s, 층마다 빼고 본다",
)
PARTS = dict(
    development=lambda: laminae.places("development"),
    evaluation=lambda: laminae.places("evaluation"),
    levels=levels.places,
)


class Gentle(laminae.Shaped):
    def __init__(self, bone, place, way, off):
        super().__init__(bone, place, "wary", off)
        self.feed, self.step = FORCE[way]


class Look(sight.Peek):
    def __init__(self, bone, place, off):
        laminae.Shaped.__init__(self, bone, place, "wary", off)
        thin = levels.thin_end(dict(along_deg=place.along_deg + off[0]))
        beyond = sight.LENS[levels.OTHER[thin]]
        self.lens = sight.Lens(bone.machine.world, bone.sample, beyond)
        self.see_mm2, self.looks = sight.SEE_MM2, 0


def attempt(place, way, at, off):
    row = dict(asdict(place), way=way, breath_mm=BREATH_MM, at=at)
    row.update(off_deg=off[0], off_mm=off[1], support_n_mm=SOFT_N_MM)
    bone = laminae.Bone(place, BREATH_MM, at, Support(k=SOFT_N_MM))
    accelerate(bone.machine)
    robot = Look(bone, place, off) if way == "look" else Gentle(bone, place, way, off)
    try:
        row.update(laminae.play(bone, robot))
    except ValueError as fault:
        reach = robot.first[0] if robot.first else bone.reach_mm()
        row.update(failed=str(fault), first_mm=round(reach, 3))
    if way == "look":
        return dict(row, looks=robot.looks)
    return dict(row, thin_n=round(robot.hardest, 2))


def table(rows):
    """A run that is out of time is counted as unfinished."""
    text = "|마지막 층을 깎는 법|닿음|최대 mm|제시간에 못 끝냄|구멍 mm²|시간 s|\n"
    text += "|---|---:|---:|---:|---:|---:|\n"
    for way, name in NAMES.items():
        some = [r for r in rows if r["way"] == way]
        done = [r for r in some if "failed" not in r]
        if done:
            text += f"|{name}" + laminae.reached(some)
            text += f"|{len(some) - len(done)}/{len(some)}"
            text += f"|{min(r['opened_mm2'] for r in done):.1f} 이상"
            text += f"|{np.median([r['time_s'] for r in done]):.0f}|\n"
    return text


def load(split="development"):
    return json.loads(SAVED[split].read_text())["rows"]


def answers(rows):
    """To the two questions, in their order."""
    wary, fine = ([r for r in rows if r["way"] == way] for way in ("wary", "fine"))
    late = sum("failed" in r for r in fine)
    return levels.compare(wary, fine), (late, len(fine))


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--part", choices=PARTS, nargs="+", default=["development"])
    p.add_argument("--way", choices=NAMES, nargs="+", default=list(NAMES))
    p.add_argument("--out", type=Path, help="where to write the runs")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.out is None:
        for split in SAVED:
            print(table(load(split)))
        return print(*answers(load("evaluation")))
    places = [place for part in args.part for place in PARTS[part]()]
    jobs = list(product(places, args.way, laminae.PHASES, laminae.WRONG))
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(attempt, *job) for job in jobs]):
            rows.append(done.result())
            print(json.dumps(rows[-1]), flush=True)
    laminae.save(args.out, rows, *laminae.TRIED, format=FORMAT)
    print(table(rows))


if __name__ == "__main__":
    main()
