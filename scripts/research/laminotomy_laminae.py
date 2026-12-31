"""Do the moves of l4-laminotomy/4 hold on laminae with the shape of real ones?

The lamina of the task is a flat plate, 6 mm thick. Here the same arm, marker, bone
law and moves meet L4 laminae from public CTs. They are 6 to 11 mm thick and their
inner face is inclined. Arm and bone only: there is no water, and the look into the
groove sees every hole. The tool stands square to the outer face, and the robot knows
the thickness and the tilt from the CT without error.

Three ways to lay the layers:
  level   each at one height, as in the task
  tilted  they turn with the depth until they lie along the inner face
  early   level, but the thin ones begin above the thinnest place of the groove

The first two were compared once more on the CTs of the evaluation, with all else fixed
before. The third had failed by then. With --wrong the robot believes a tilt and a
thickness that are off, by OFF each way, on every lamina of both parts. It lays

  tilted  as above
  wary    the thin layers begin sooner by what a CT may be wrong at one end, and a hole
          that is too small is cut deeper
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drillbench.studio import laminotomy, laminotomy_four
from drillbench.studio.breath import Breath, Support
from drillbench.studio.embed import GAPS
from drillbench.studio.fluted import SPACED
from drillbench.studio.lamina import RADIUS, TOP, Experiment
from drillbench.studio.laminotomy import PLAN
from drillbench.studio.wedge import Envelope, Wedge, fit_planes

from .laminotomy_policy import A, ACROSS, ALONG, B, BESIDE, LIMITS
from .laminotomy_riding import Looking, Watching
from .wedge_study import ranks, sites

FORMAT = "drillbench.laminotomy-laminae/1"
WAYS = "level", "tilted", "early"
TRIED = dict(development=WAYS, evaluation=WAYS[:2])  # by the part of the CTs
WARY = "tilted", "wary"  # with a CT that is wrong
THIN_MM = 0.75  # above the inner face, where the thin layers begin
SEEN_MM2 = 0.2  # smallest hole that ends the search
DURA_MM, LIGAMENT_MM = GAPS["dura"], GAPS["ligament"]  # behind the inner face
HALF_MM = 0.5 * float(np.linalg.norm(np.subtract(A, B)))  # of the groove
PHASES = 0.13, 0.63  # of the breath, at the start
STEEP_DEG = 12.0
OFF = 5.0, 0.5  # degrees along the groove and mm of thickness that a CT may be wrong by
WRONG = [(a * OFF[0], b * OFF[1]) for a, b in product((-1, 1), repeat=2)]
SPARE_MM = OFF[1] + HALF_MM * math.tan(math.radians(OFF[0]))  # at one end of the groove


@dataclass(frozen=True)
class Place:
    """One lamina as the tool sees it. Head end up, angles of the inner face."""

    site: str
    thickness_mm: float
    across_deg: float
    along_deg: float
    net: int = 0

    def sample(self):
        """The planned groove is turned against the axes of the specimen."""
        across, along = (math.tan(math.radians(a)) for a in self.angles())
        x, y = along * ALONG - across * ACROSS
        return Wedge(
            thickness=self.thickness_mm,
            inner_x_deg=math.degrees(math.atan(x)),
            inner_y_deg=math.degrees(math.atan(y)),
            net=self.net,
        )

    def angles(self):
        return self.across_deg, self.along_deg


def square(row, site, net):
    """The lamina of a CT in the frame of a tool that is square to its outer face."""
    w = fit_planes(Envelope.unpack(row["patch"]), net=net).wedge
    outer, inner = w.normals
    along = np.array([0.0, 1.0, w.slopes[0, 1]])
    along /= np.linalg.norm(along)
    m = np.array([np.cross(along, outer), along, outer]) @ inner
    slopes = -m[:2] / m[2]
    return Place(
        site,
        float(w.thickness * inner[2] / (outer @ inner)),
        *(float(np.degrees(np.arctan(s))) for s in slopes),
        net,
    )


def source(split):
    return Path(f"benchmarks/laminar-{split}.json")


def saved(split):
    """Of a part of the CTs, or "off" for both with a wrong tilt and thickness."""
    return Path(f"benchmarks/laminotomy-laminae-{split}.json")


def places(split="development"):
    found = sites(json.loads(source(split).read_text()))
    return [square(row, site, ranks()[site]) for site, row in found.items()]


class Bone(laminotomy_four.Laminotomy):
    """The arm, the moving bone and the marker of an episode, without the water."""

    opened_mm2 = laminotomy.Laminotomy.opened_mm2

    def __init__(self, place, breath_mm, at, support=None):
        thick, seed = place.thickness_mm, place.net
        self._case = SimpleNamespace(rise_mm=0.0, seed=seed, thickness_mm=thick)
        self._shift = np.zeros(3)
        self.sample = place.sample()
        breath = Breath(breath_mm, at)
        self.machine = laminotomy_four.Machine(
            Experiment(lamina=self.sample, fluted_law=SPACED),
            start_mm=np.array(PLAN.start_mm),
            rpm=0.0,
            breath=breath,
            support=support or Support(),
            tracker=laminotomy_four.Tracker(breath, seed),
            lost="never",
            thickness=thick,
        )
        self.entry = SimpleNamespace(bath=SimpleNamespace(elapsed_us=0))
        self.seen, self.deepest = 0, -math.inf

    def observe(self):
        arm, t = self._arm(), self.entry.bath.elapsed_us * 1.0e-6
        height, there = self.machine.tracker.read(t)
        return laminotomy_four.Observation(
            time_s=t,
            tip_mm=tuple(map(float, arm[-1, :3])),
            arm=arm,
            mouth_mm=BESIDE,
            height_cm=50.0,
            irrigation=True,
            valve=True,
            vacuum_mmhg=-80.0,
            _camera=None,
            bone_mm=height if there else None,
        )

    def step(self, motion):
        self.entry.bath.elapsed_us += 100_000
        us = self.entry.bath.elapsed_us
        self.machine.run(us, self.machine.drive(motion, 0.1))
        return self.observe()

    def reach_mm(self):
        """How far the turning burr has been beyond the inner face, along its normal."""
        s = self.machine.tape.trial.samples[self.seen :]
        self.seen += len(s)
        s = s[s["rpm"] > laminotomy.TURNING_RPM]
        if len(s):
            p = s["tip_mm"] - TOP
            low = self.sample.heights(p[:, 0], p[:, 1])[1]
            past = RADIUS - (p[:, 2] - low) * self.sample.normals[1, 2]
            self.deepest = max(self.deepest, float(past.max()))
        return self.deepest


class Shaped(Looking):
    """The moves of `follow` for a lamina of another thickness and tilt."""

    feed, step = 2.0, 0.3  # mm/s and mm, of the thin layers
    hardest = 0.0  # N, mean over a thin layer

    def __init__(self, bone, place, way, off=(0.0, 0.0)):
        super().__init__(("clear", "draw", "release"), LIMITS[laminotomy_four.TASK])
        self.bone, self.thick = bone, place.thickness_mm + off[1]
        across = math.tan(math.radians(place.across_deg))
        along = math.tan(math.radians(place.along_deg + off[0]))
        tilted = way in WARY
        self.tilt = along if tilted else 0.0
        self.steep = math.hypot(1.0, along, across) if tilted else 1.0
        sooner = dict(early=HALF_MM * abs(along), wary=SPARE_MM).get(way, 0.0)
        self.stop = self.thick - THIN_MM - sooner  # of the thick layers
        self.fills = way == "wary"  # up to the area that the task asks for
        self.first = None  # reach and opening when a hole is seen for the first time
        self.done = False

    def lay(self, xy, depth):
        """Height of the burr centre in a layer, `depth` below the outer face midway."""
        share = min(1.0, depth / (self.thick - THIN_MM))
        lift = RADIUS * (1.0 + share * (self.steep - 1.0))
        return self.surface + lift - depth + share * self.tilt * float(xy @ ALONG)

    def layer(self, start, end, depth, speed=2.5):
        self.depth, note = depth, f"cut {depth:.2f}"
        over = self.lay(start, self.bottom - 0.1)
        if self.o.tip_mm[2] > over + 0.2:
            yield from self.go(start, self.o.tip_mm[2], 6.5, PLAN.rpm, "down")
            yield from self.go(start, over, 5.0, PLAN.rpm, "down")
        yield from self.go(start, self.lay(start, depth), 1.0, PLAN.rpm, note)
        loads, steady = [], 0
        for command in self.go(end, self.lay(end, depth), speed, PLAN.rpm, note):
            yield command
            steady += 1
            if steady > 2:
                loads.append(np.linalg.norm(self.o.arm[:, 3:6], axis=1).mean())
        self.bottom = depth
        return float(np.mean(loads)) if loads else 0.0

    def bulk(self):
        """An odd number of thick layers, so that it ends at B as in the task."""
        n, ends = max(3, 2 * round((self.stop / 0.75 - 1) / 2) + 1), (A, B)
        for k in range(n):
            depth = self.stop * (k + 1) / n
            yield from self.layer(ends[k % 2], ends[1 - k % 2], depth)

    def thin(self, ratio):
        ends = B, A
        while self.bottom < self.thick + LIGAMENT_MM:
            load = yield from self.layer(*ends, self.bottom + self.step, self.feed)
            ends = ends[::-1]
            if load < ratio * self.hardest:
                return
            self.hardest = max(self.hardest, load)
        raise ValueError("The resistance never fell")

    def inspect(self, patience=6.0):
        """A look that sees every hole. Without one it cuts a layer more."""
        yield from self.out(5.5, "lift")
        while self.bone.opened_mm2 < SEEN_MM2:
            yield from self.layer(B, A, self.bottom + self.step, self.feed)
            yield from self.out(5.5, "lift")
        self.first = self.bone.reach_mm(), self.bone.opened_mm2

    def out(self, height, note):
        """Turning until it is past the wall of a groove that is this deep."""
        x, y, z = self.o.tip_mm
        free = max(z, min(RADIUS + self.surface + 0.5, height))
        yield from self.reach((x, y, free), 6.5, PLAN.rpm, note)
        yield from self.reach((x, y, height), 6.5, 0.0, note)

    def steps(self):
        yield from self.touch_off()
        yield from self.start()
        yield from self.bulk()
        yield from self.thin(self.limits.open)
        yield from self.inspect()
        yield from self.widen(0.6)
        while self.fills and self.bone.opened_mm2 < PLAN.need_mm2:
            yield from self.widen(0.3)
        self.done = True

    def widen(self, deeper):
        depth = self.bottom + deeper
        yield from self.layer(B, A, depth, 2.0)
        yield from self.layer(A, B, depth, 5.0)
        yield from self.out(5.5, "leave")


def run(place, way, breath_mm, at, off=(0.0, 0.0)):
    bone = Bone(place, breath_mm, at)
    return play(bone, Shaped(bone, place, way, off))


def play(bone, inner):
    act, o = Watching(inner), bone.observe()
    while o.time_s < PLAN.limit_s:
        try:
            command = act(o)
        except StopIteration:
            break
        o = bone.step(command.arm)
    if not inner.done:
        raise ValueError("did not finish")
    first_mm, first_mm2 = inner.first
    return dict(
        first_mm=round(first_mm, 3),
        first_mm2=round(first_mm2, 2),
        end_mm=round(bone.reach_mm(), 3),
        opened_mm2=round(bone.opened_mm2, 2),
        time_s=round(o.time_s, 1),
    )


def attempt(place, way, breath_mm, at, off=(0.0, 0.0)):
    """A run that does not come to its end counts too."""
    row = dict(asdict(place), way=way, breath_mm=breath_mm, at=at)
    if any(off):
        row.update(off_deg=off[0], off_mm=off[1])
    try:
        return dict(row, **run(place, way, breath_mm, at, off))
    except ValueError as fault:
        return dict(row, failed=str(fault))


def steepness(row):
    return abs(row["along_deg"]) >= STEEP_DEG


def reached(rows):
    """Two cells. Runs at the height of the dura at the first hole, and the farthest."""
    first = [r["first_mm"] for r in rows]
    if not first:
        return "|–|–"
    return f"|{sum(x >= DURA_MM for x in first)}/{len(first)}|{max(first):.2f}"


def table(development, evaluation):
    """How far the burr was beyond a breathing bone when it saw the first hole."""
    text = "|홈을 따라 기운 각도|층|개발: 닿음|최대 mm|처음 보는 곳: 닿음|최대 mm|구멍 mm²|\n"
    text += "|---|---|---:|---:|---:|---:|---:|\n"
    names = dict(level="수평", tilted="기울기대로", early="수평, 얇은 층을 일찍")
    for steep in (True, False):
        for way in WAYS:
            parts = [
                [
                    r
                    for r in rows
                    if (steepness(r), r["way"]) == (steep, way) and r["breath_mm"] > 0.0
                ]
                for rows in (development, evaluation)
            ]
            text += f"|{'12° 이상' if steep else '12° 미만'}|{names[way]}"
            text += "".join(map(reached, parts))
            text += f"|{min(r['opened_mm2'] for r in sum(parts, [])):.1f} 이상|\n"
    return text


def slips(rows):
    """The same for layers along the tilt, by what the robot believed wrongly."""
    known = [{p.site for p in places(split)} for split in TRIED]
    names = dict(tilted="그대로", wary="일찍")
    text = "|CT에서 잘못 읽은 값|얇은 층|개발용: 닿음|최대 mm|평가용: 닿음|최대 mm"
    text += "|구멍 mm²|시간 s|\n|---|---|---:|---:|---:|---:|---:|---:|\n"
    for (deg, mm), way in product(WRONG, WARY):
        belief = deg, mm, way
        some = [r for r in rows if (r["off_deg"], r["off_mm"], r["way"]) == belief]
        text += f"|기울기 {deg:+.0f}°, 두께 {mm:+.1f} mm|".replace("-", "−") + names[way]
        for part in known:
            text += reached([r for r in some if r["site"] in part])
        text += f"|{min(r['opened_mm2'] for r in some):.1f} 이상"
        text += f"|{np.median([r['time_s'] for r in some]):.0f}|\n"
    return text


def save(path, rows, *splits, format=FORMAT):
    """One run per line. The shapes come from public CTs, see CT_LAMINA.md."""
    key = "site", "way", "lens", "see_mm2", "breath_mm", "at", "off_deg", "off_mm"
    rows = sorted(rows, key=lambda r: [r.get(k, 0.0) for k in key])
    names = ", ".join(source(split).name for split in splits)
    head = dict(format=format, source=names, license="CC BY-SA 4.0")
    lines = ",\n".join(json.dumps(r) for r in rows)
    path.write_text(f'{json.dumps(head)[:-1]}, "rows": [\n{lines}\n]}}\n')


def load(split):
    return json.loads(saved(split).read_text())["rows"]


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", choices=TRIED, default="development")
    p.add_argument("--out", type=Path, help="where to write the runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--site", nargs="*", help="only these, as in 034-L4-L")
    p.add_argument("--breath", nargs="*", type=float, help="0, 1.1 and 1.5 mm")
    p.add_argument("--wrong", action="store_true", help="tilt and thickness are off")
    args = p.parse_args()
    if args.out is None:
        return print(slips(load("off")) if args.wrong else table(*map(load, TRIED)))
    splits = list(TRIED) if args.wrong else [args.split]
    breaths = args.breath or ([1.5] if args.wrong else [0.0, 1.1, 1.5])
    jobs = [
        (place, way, breath, at, off)
        for off in (WRONG if args.wrong else [(0.0, 0.0)])
        for breath in breaths
        for at in (PHASES if breath else PHASES[:1])
        for split in splits
        for way in (WARY if args.wrong else TRIED[split])
        for place in places(split)
        if not args.site or place.site in args.site
    ]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(attempt, *job) for job in jobs]):
            rows.append(done.result())
            print(json.dumps(rows[-1]), flush=True)
    save(args.out, rows, *splits)


if __name__ == "__main__":
    main()
