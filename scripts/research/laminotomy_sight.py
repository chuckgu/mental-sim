"""Can a look at the floor replace the tilt of the lamina? An upper bound.

A robot that does not know the tilt lays level layers on the breathing laminae of
`laminotomy_laminae`. The water is always clear, so the lens sees every hole that
neither the bone nor the burr and its shaft hide. The real picture is never better.

  watch   it looks all the time while it cuts, and stops at the first hole
  peek    it takes the burr out and looks, before and after every thin layer

The lens stands where the task has it, over the tail end of the groove, or over the
head end. A hole counts as seen from 0.1 mm² on, and once more only from 1 mm² on. A
hole found early may be too small. The robot is told so and cuts deeper. All of this
was fixed before the CTs of the evaluation were cut, once.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from drillbench.scope.material import CAM
from drillbench.studio.coupled import shaft_radius
from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.laminotomy_four import DRAWN

from . import laminotomy_laminae as laminae
from .laminotomy_policy import A, B

FORMAT = "drillbench.laminotomy-sight/1"
TAIL = CAM.origin - TOP
LENS = dict(tail=TAIL, head=TAIL * (-1.0, -1.0, 1.0))
SEE_MM2, WELL_MM2 = 0.1, 1.0  # about 60 and 600 pixels of the picture
TRIED = (
    ("watch", "tail", SEE_MM2),
    ("peek", "tail", SEE_MM2),
    ("peek", "tail", WELL_MM2),
    ("peek", "head", SEE_MM2),
)
BREATHS = 1.1, 1.5
FINE = 3  # points per column, each way
REACH_MM = np.arange(0.0, 16.0, 0.1)  # along a line of sight, past the outer face
NAMES = {
    ("level", None, None): "수평, 힘이 떨어지면 본다",
    ("watch", "tail", SEE_MM2): "수평, 깎는 내내 본다",
    ("peek", "tail", SEE_MM2): "수평, 층마다 버를 빼고 본다",
    ("peek", "tail", WELL_MM2): "수평, 층마다 빼고 보지만 1 mm²부터 알아본다",
    ("peek", "head", SEE_MM2): "수평, 층마다 버를 빼고 머리 쪽에서 본다",
    ("tilted", None, None): "기울기대로, 힘이 떨어지면 본다",
}


class Lens:
    """How much of the open floor is seen from one place."""

    def __init__(self, world, sample, place):
        self.world, self.place = world, np.asarray(place)
        g = world.grid
        self.origin = np.array([a[0] for a in g.axes]) - TOP
        part = (np.arange(FINE) - (FINE - 1) / 2) * g.h / FINE
        x, y, dx, dy = np.meshgrid(
            g.axes[0] - TOP[0], g.axes[1] - TOP[1], part, part, indexing="ij"
        )
        x, y = x + dx, y + dy
        self.floor = np.stack((x, y, sample.heights(x, y)[1]), axis=-1)

    def __call__(self, tool=True):
        """Area in mm² in the plane of the inner face. The tool may be out of sight."""
        g = self.world.grid
        left = g.solid * (1.0 - g.wear)
        shown = self.world.columns & (left.max(axis=2) < DRAWN)
        if not shown.any():
            return 0.0
        p = self.floor[shown].reshape(-1, 3)
        ray = self.place - p
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        way = p[:, None] + REACH_MM[:, None] * ray[:, None]
        cells = ((way - self.origin) / g.h).reshape(-1, 3).T
        bone = map_coordinates(left, cells, order=1).reshape(len(p), -1)
        free = bone.max(axis=1) < DRAWN
        if tool:
            free &= ~self._behind_tool(p, ray, way)
        return float(np.count_nonzero(free)) * (g.h / FINE) ** 2

    def _behind_tool(self, p, ray, way):
        tip = self.world.drive.tip - TOP
        to = tip - p
        near = np.clip((to * ray).sum(axis=1), 0.0, None)
        burr = np.linalg.norm(to - near[:, None] * ray, axis=1) < RADIUS
        aside = np.hypot(way[..., 0] - tip[0], way[..., 1] - tip[1])
        shaft = (aside < shaft_radius(RADIUS)) & (way[..., 2] > tip[2])
        return burr | shaft.any(axis=1)


class Seen(Exception):
    """A hole came into sight, so the layer ends here."""


class Watch(laminae.Shaped):
    """Level layers. Stops as soon as the picture shows a hole."""

    def __init__(self, bone, place, lens, see_mm2):
        super().__init__(bone, place, "level")
        self.fills, self.see_mm2 = True, see_mm2
        self.lens = Lens(bone.machine.world, bone.sample, LENS[lens])
        self.looks = 0

    def layer(self, start, end, depth, speed=2.5):
        cut = super().layer(start, end, depth, speed)
        while True:
            try:
                command = next(cut)
            except StopIteration as done:
                return done.value
            yield command
            if self.first is None and self.lens() >= self.see_mm2:
                self.bottom = depth
                raise Seen

    def bulk(self):
        yield from self.until_seen(super().bulk())

    def thin(self, ratio):
        if self.first is None:
            yield from self.until_seen(super().thin(ratio))

    def until_seen(self, layers):
        try:
            yield from layers
        except Seen:
            yield from self.out(5.5, "lift")
            self.first = self.bone.reach_mm(), self.bone.opened_mm2

    def inspect(self, patience=6.0):
        """Without a hole in the picture the falling force ends the search."""
        self.looks += 1
        if self.first is None:
            yield from super().inspect(patience)


class Peek(Watch):
    """Level layers. The force says nothing, only looks without the burr count."""

    def layer(self, start, end, depth, speed=2.5):
        return (yield from laminae.Shaped.layer(self, start, end, depth, speed))

    def thin(self, ratio):
        while self.bottom < self.thick + laminae.LIGAMENT_MM:
            yield from self.out(5.5, "lift")
            self.looks += 1
            if self.lens(tool=False) >= self.see_mm2:
                self.first = self.bone.reach_mm(), self.bone.opened_mm2
                return
            yield from self.layer(B, A, self.bottom + 0.3, 2.0)
        raise ValueError("Never saw a hole")

    def inspect(self, patience=6.0):
        return
        yield


WAYS = dict(watch=Watch, peek=Peek)


def run(place, way, lens, see_mm2, breath_mm, at):
    bone = laminae.Bone(place, breath_mm, at)
    robot = WAYS[way](bone, place, lens, see_mm2)
    return dict(laminae.play(bone, robot), looks=robot.looks)


def attempt(place, way, lens, see_mm2, breath_mm, at):
    row = dict(asdict(place), way=way, lens=lens, see_mm2=see_mm2)
    row.update(breath_mm=breath_mm, at=at)
    try:
        return dict(row, **run(place, way, lens, see_mm2, breath_mm, at))
    except ValueError as fault:
        return dict(row, failed=str(fault))


def saved(split):
    return Path(f"benchmarks/laminotomy-sight-{split}.json")


def load(split):
    """The lookers, and the same laminae and breaths cut by force and by the tilt."""
    known = [
        r
        for r in laminae.load(split)
        if r["breath_mm"] in BREATHS and (r["way"], None, None) in NAMES
    ]
    return known + json.loads(saved(split).read_text())["rows"]


def table(*parts):
    """What each robot knew when the burr was farthest out before it saw a hole."""
    text = "|홈을 따라 기운 각도|층과 구멍을 찾는 법|개발용: 닿음|최대 mm"
    text += "|평가용: 닿음|최대 mm|구멍 mm²|시간 s|\n"
    text += "|---|---|---:|---:|---:|---:|---:|---:|\n"
    for steep in (True, False):
        for tried, name in NAMES.items():
            found = [
                [
                    r
                    for r in rows
                    if (r["way"], r.get("lens"), r.get("see_mm2")) == tried
                    and laminae.steepness(r) == steep
                ]
                for rows in parts
            ]
            text += f"|{'12° 이상' if steep else '12° 미만'}|{name}"
            text += "".join(map(laminae.reached, found))
            some = sum(found, [])
            text += f"|{min(r['opened_mm2'] for r in some):.1f} 이상"
            text += f"|{np.median([r['time_s'] for r in some]):.0f}|\n"
    return text


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", choices=laminae.TRIED, default="development")
    p.add_argument("--out", type=Path, help="where to write the runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--site", nargs="*", help="only these, as in 034-L4-L")
    args = p.parse_args()
    if args.out is None:
        return print(table(*map(load, laminae.TRIED)))
    jobs = [
        (place, *tried, breath, at)
        for breath in BREATHS
        for at in laminae.PHASES
        for tried in TRIED
        for place in laminae.places(args.split)
        if not args.site or place.site in args.site
    ]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(attempt, *job) for job in jobs]):
            rows.append(done.result())
            print(json.dumps(rows[-1]), flush=True)
    laminae.save(args.out, rows, args.split, format=FORMAT)


if __name__ == "__main__":
    main()
