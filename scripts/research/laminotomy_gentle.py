"""Does a bone that gives way spoil the rule for a wrong CT, and do gentler layers help?

A burr presses the bone down. When the inner face opens, the resistance is gone and the
bone springs back towards the burr, by the force over the stiffness of what holds it.
The robot learns of it a tenth of a second later. `laminotomy_laminae --wrong` held the
bone with 9.27 N/mm, the firmer of the two supports of the task. Here it is the softer
one. The tilt and the thickness that the robot believes are off as they were there.

  wary   thin layers of 0.3 mm at 2 mm/s, begun 0.63 mm sooner
  slow   the same at 1 mm/s
  fine   layers of 0.15 mm at 2 mm/s
  both   layers of 0.15 mm at 1 mm/s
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

FORMAT = "drillbench.laminotomy-gentle/1"
SOFT_N_MM = 5.0
BREATH_MM = 1.5
WAYS = dict(wary=(2.0, 0.3), slow=(1.0, 0.3), fine=(2.0, 0.15), both=(1.0, 0.15))
PARTS = dict(
    development=lambda: laminae.places("development"),
    evaluation=lambda: laminae.places("evaluation"),
    levels=levels.places,
)


class Gentle(laminae.Shaped):
    def __init__(self, bone, place, way, off):
        super().__init__(bone, place, "wary", off)
        self.feed, self.step = WAYS[way]


def attempt(place, way, at, off):
    row = dict(asdict(place), way=way, breath_mm=BREATH_MM, at=at)
    row.update(off_deg=off[0], off_mm=off[1], support_n_mm=SOFT_N_MM)
    bone = laminae.Bone(place, BREATH_MM, at, Support(k=SOFT_N_MM))
    accelerate(bone.machine)
    robot = Gentle(bone, place, way, off)
    try:
        row.update(laminae.play(bone, robot))
    except ValueError as fault:
        row.update(failed=str(fault), first_mm=round(bone.reach_mm(), 3))
    return dict(row, thin_n=round(robot.hardest, 2))


def table(rows):
    text = "|얇은 층|닿음|최대 mm|층의 평균 힘 N|구멍 mm²|시간 s|\n"
    text += "|---|---:|---:|---:|---:|---:|\n"
    for way, (feed, step) in WAYS.items():
        some = [r for r in rows if r["way"] == way]
        if some:
            text += f"|{step:.2f} mm씩, {feed:.0f} mm/s" + laminae.reached(some)
            text += f"|{np.median([r['thin_n'] for r in some]):.2f}"
            text += f"|{min(r.get('opened_mm2', 0.0) for r in some):.1f} 이상"
            text += f"|{np.median([r['time_s'] for r in some if 'time_s' in r]):.0f}|\n"
    return text


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--part", choices=PARTS, nargs="+", default=["development"])
    p.add_argument("--way", choices=WAYS, nargs="+", default=list(WAYS))
    p.add_argument("--out", type=Path, required=True, help="where to write the runs")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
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
