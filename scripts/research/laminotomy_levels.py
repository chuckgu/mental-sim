"""Do the rules for inclined laminae hold on vertebrae that nobody had cut before?

`laminotomy_laminae` and `laminotomy_sight` found their rules on 22 laminae of L4. All
of the steep ones are thinner at the head end. Here the same moves meet the laminae of
L3 and L5 from the same people. Seven of the steep ones are thinner at the tail end, so
the lens has to stand over the head end there if the rule is right.

Fixed before the first of them was cut, when only their shapes were known:

  1. On laminae of 12 degrees and more, a robot that looks after every thin layer with
     the lens opposite to the thin end never reaches the height of the dura before it
     sees the hole. From above the thin end it does so more often. A person counts
     once, and the test is the exact sign-flip test of the ranked rounds.
  2. With a tilt and a thickness that are off by OFF, thin layers that begin SPARE_MM
     sooner never reach that height, and every opening gets its 8 mm².
  3. With the right tilt, layers along the inner face never reach it.

The first and the third held. The second did not: 1 of 352 runs reached it.

A robot that never sees a hole is taken to be as far out as it went. The quick contact
solver of the practice ground cuts. The tests repeat a published run of L4 with it.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.dry_native import accelerate

from . import laminotomy_laminae as laminae
from . import laminotomy_sight as sight
from .laminotomy_exam import luck

FORMAT = "drillbench.laminotomy-levels/1"
SAVED = Path("benchmarks/laminotomy-levels.json")
LEVELS = "L3", "L5"
NETS = 32  # pieces of the strut net inside the bone
KNOWN = ("level", None), ("tilted", None), ("peek", "tail"), ("peek", "head")
KNOWN_FORCE = "level", "tilted"  # both look when the force falls
OTHER = dict(tail="head", head="tail")
METHODS = dict(
    level="수평, 힘이 떨어지면 본다",
    watch="수평, 깎는 내내 본다",
    beyond="수평, 층마다 빼고 얇은 쪽의 맞은편에서 본다",
    above="수평, 층마다 빼고 얇은 쪽 위에서 본다",
    tilted="기울기대로, 힘이 떨어지면 본다",
)


class Bone(laminae.Bone):
    """The same bone and arm, solved ten times faster."""

    def __init__(self, place, breath_mm, at):
        super().__init__(place, breath_mm, at)
        accelerate(self.machine)


def places():
    found = [
        row
        for split in laminae.TRIED
        for scan in json.loads(laminae.source(split).read_text())["scans"]
        for row in scan["windows"]
        if row["site"].split("-")[1] in LEVELS and "patch" in row
    ]
    return [laminae.square(row, row["site"], k % NETS) for k, row in enumerate(found)]


def thin_end(row):
    return "head" if row["along_deg"] > 0.0 else "tail"


def jobs():
    """With the right shape and both breaths, then with a wrong one and the deeper."""
    for place in places():
        for (way, lens), breath, at in product(KNOWN, sight.BREATHS, laminae.PHASES):
            yield place, way, lens, breath, at, (0.0, 0.0)
        for way, at, off in product(laminae.WARY, laminae.PHASES, laminae.WRONG):
            yield place, way, None, sight.BREATHS[-1], at, off


def attempt(place, way, lens, breath_mm, at, off):
    row = dict(asdict(place), way=way, breath_mm=breath_mm, at=at)
    row.update(dict(lens=lens) if lens else {})
    row.update(dict(off_deg=off[0], off_mm=off[1]) if any(off) else {})
    bone = Bone(place, breath_mm, at)
    if lens:
        robot = sight.WAYS[way](bone, place, lens, sight.SEE_MM2)
    else:
        robot = laminae.Shaped(bone, place, way, off)
    try:
        return dict(row, **laminae.play(bone, robot))
    except ValueError as fault:
        return dict(row, failed=str(fault), first_mm=round(bone.reach_mm(), 3))


def load():
    return json.loads(SAVED.read_text())["rows"]


def method(row):
    """The way, and after the burr came out also from which side the lens looked."""
    if row["way"] != "peek":
        return row["way"]
    return "above" if row["lens"] == thin_end(row) else "beyond"


def touches(rows, people):
    """Runs of every person that were at the height of the dura without a hole seen."""
    hit = [r["site"][:3] for r in rows if r["first_mm"] >= laminae.DURA_MM]
    return [hit.count(person) for person in people]


def compare(first, second):
    """Touches in both groups of runs, and how likely chance alone is so far apart."""
    people = sorted({r["site"][:3] for r in first + second})
    a, b = touches(first, people), touches(second, people)
    return sum(a), len(first), sum(b), len(second), len(people), luck(a, b)


def answers(rows):
    """To the three questions, in their order."""
    right = [r for r in rows if "off_deg" not in r]
    looks = [r for r in right if r["way"] == "peek" and laminae.steepness(r)]
    wrong = [r for r in rows if "off_deg" in r]
    return dict(
        lens=compare(
            [r for r in looks if r["lens"] == thin_end(r)],
            [r for r in looks if r["lens"] == OTHER[thin_end(r)]],
        ),
        wrong=compare(*([r for r in wrong if r["way"] == w] for w in laminae.WARY)),
        tilt=compare(*([r for r in right if r["way"] == w] for w in KNOWN_FORCE)),
    )


def parts():
    """Runs with the right shape on the laminae that settled the ways, then the rest."""
    chosen, fresh = (
        [r for r in sight.load(split) if r.get("see_mm2") in (None, sight.SEE_MM2)]
        for split in laminae.TRIED
    )
    return chosen, fresh + [r for r in load() if "off_deg" not in r]


def looking(chosen, fresh):
    """How far out the burr was when the robot saw the first hole."""
    text = "|홈을 따라 기운 각도|층과 구멍을 찾는 법|방법을 정한 14곳: 닿음|최대 mm"
    text += "|처음 보는 52곳: 닿음|최대 mm|시간 s|\n"
    text += "|---|---|---:|---:|---:|---:|---:|\n"
    for steep in (True, False):
        for way, name in METHODS.items():
            some = [
                [r for r in rows if (method(r), laminae.steepness(r)) == (way, steep)]
                for rows in (chosen, fresh)
            ]
            text += f"|{'12° 이상' if steep else '12° 미만'}|{name}"
            text += "".join(map(laminae.reached, some))
            times = [r["time_s"] for r in sum(some, []) if "time_s" in r]
            text += f"|{np.median(times):.0f}|\n"
    return text


def slips(old, new):
    """The same for layers along the tilt, by what the robot believed wrongly."""
    names = dict(tilted="그대로", wary="일찍")
    text = "|CT에서 잘못 읽은 값|얇은 층|규칙을 정한 L4 22곳: 닿음|최대 mm"
    text += "|처음 보는 L3·L5 44곳: 닿음|최대 mm|구멍 mm²|시간 s|\n"
    text += "|---|---|---:|---:|---:|---:|---:|---:|\n"
    for (deg, mm), way in product(laminae.WRONG, laminae.WARY):
        belief = deg, mm, way
        some = [
            [r for r in rows if (r.get("off_deg"), r.get("off_mm"), r["way"]) == belief]
            for rows in (old, new)
        ]
        text += f"|기울기 {deg:+.0f}°, 두께 {mm:+.1f} mm|".replace("-", "−") + names[way]
        text += "".join(map(laminae.reached, some))
        text += f"|{min(r['opened_mm2'] for r in sum(some, [])):.1f} 이상"
        text += f"|{np.median([r['time_s'] for r in sum(some, [])]):.0f}|\n"
    return text


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, help="where to write the runs")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.out is None:
        print(slips(laminae.load("off"), load()), looking(*parts()), sep="\n")
        return print(json.dumps(answers(load()), indent=1))
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(attempt, *job) for job in jobs()]):
            rows.append(done.result())
            print(json.dumps(rows[-1]), flush=True)
    laminae.save(args.out, rows, *laminae.TRIED, format=FORMAT)


if __name__ == "__main__":
    main()
