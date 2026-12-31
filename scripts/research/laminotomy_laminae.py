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
before. The third had failed by then.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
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
THIN_MM = 0.75  # above the inner face, where the thin layers begin
SEEN_MM2 = 0.2  # smallest hole that ends the search
DURA_MM, LIGAMENT_MM = GAPS["dura"], GAPS["ligament"]  # behind the inner face
HALF_MM = 0.5 * float(np.linalg.norm(np.subtract(A, B)))  # of the groove
PHASES = 0.13, 0.63  # of the breath, at the start
STEEP_DEG = 12.0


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
    return Path(f"benchmarks/laminotomy-laminae-{split}.json")


def places(split="development"):
    found = sites(json.loads(source(split).read_text()))
    return [square(row, site, ranks()[site]) for site, row in found.items()]


class Bone(laminotomy_four.Laminotomy):
    """The arm, the moving bone and the marker of an episode, without the water."""

    opened_mm2 = laminotomy.Laminotomy.opened_mm2

    def __init__(self, place, breath_mm, at):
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
            support=Support(),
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

    def __init__(self, bone, place, way):
        super().__init__(("clear", "draw", "release"), LIMITS[laminotomy_four.TASK])
        self.bone, self.thick = bone, place.thickness_mm
        across, along = (math.tan(math.radians(a)) for a in place.angles())
        tilted = way == "tilted"
        self.tilt = along if tilted else 0.0
        self.steep = math.hypot(1.0, along, across) if tilted else 1.0
        near = HALF_MM * abs(along) if way == "early" else 0.0
        self.stop = self.thick - THIN_MM - near  # of the thick layers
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
        hardest, ends = 0.0, (B, A)
        while self.bottom < self.thick + LIGAMENT_MM:
            load = yield from self.layer(*ends, self.bottom + 0.3, 2.0)
            ends = ends[::-1]
            if load < ratio * hardest:
                return
            hardest = max(hardest, load)
        raise ValueError("The resistance never fell")

    def inspect(self, patience=6.0):
        """A look that sees every hole. Without one it cuts a layer more."""
        yield from self.out(5.5, "lift")
        while self.bone.opened_mm2 < SEEN_MM2:
            yield from self.layer(B, A, self.bottom + 0.3, 2.0)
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
        depth = self.bottom + 0.6
        yield from self.layer(B, A, depth, 2.0)
        yield from self.layer(A, B, depth, 5.0)
        yield from self.out(5.5, "leave")
        self.done = True


def run(place, way, breath_mm, at):
    bone = Bone(place, breath_mm, at)
    inner = Shaped(bone, place, way)
    act, o = Watching(inner), bone.observe()
    while o.time_s < PLAN.limit_s:
        try:
            command = act(o)
        except StopIteration:
            break
        o = bone.step(command.arm)
    if not inner.done:
        raise ValueError(f"{place.site} did not finish")
    first_mm, first_mm2 = inner.first
    return dict(
        asdict(place),
        way=way,
        breath_mm=breath_mm,
        at=at,
        first_mm=round(first_mm, 3),
        first_mm2=round(first_mm2, 2),
        end_mm=round(bone.reach_mm(), 3),
        opened_mm2=round(bone.opened_mm2, 2),
        time_s=round(o.time_s, 1),
    )


def attempt(*job):
    """A run that does not come to its end counts too."""
    try:
        return run(*job)
    except ValueError as fault:
        place, way, breath, at = job
        return dict(asdict(place), way=way, breath_mm=breath, at=at, failed=str(fault))


def table(development, evaluation):
    """How far the burr was beyond a breathing bone when it saw the first hole."""
    text = "|홈을 따라 기운 각도|층|개발: 닿음|최대 mm|처음 보는 곳: 닿음|최대 mm|구멍 mm²|\n"
    text += "|---|---|---:|---:|---:|---:|---:|\n"
    names = dict(level="수평", tilted="기울기대로", early="수평, 얇은 층을 일찍")
    for steep in (True, False):
        for way in WAYS:
            text += f"|{'12° 이상' if steep else '12° 미만'}|{names[way]}"
            areas = []
            for rows in (development, evaluation):
                some = [
                    r
                    for r in rows
                    if (abs(r["along_deg"]) >= STEEP_DEG) == steep
                    and r["breath_mm"] > 0.0
                    and r["way"] == way
                ]
                if some:
                    first = [r["first_mm"] for r in some]
                    text += f"|{sum(x >= DURA_MM for x in first)}/{len(some)}"
                    text += f"|{max(first):.2f}"
                    areas += [r["opened_mm2"] for r in some]
                else:
                    text += "|–|–"
            text += f"|{min(areas):.1f} 이상|\n"
    return text


def save(path, rows, split):
    """One run per line. The shapes come from public CTs, see CT_LAMINA.md."""
    key = "site", "way", "breath_mm", "at"
    rows = sorted(rows, key=lambda r: [r[k] for k in key])
    head = dict(format=FORMAT, source=source(split).name, license="CC BY-SA 4.0")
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
    p.add_argument("--breath", nargs="*", type=float, default=[0.0, 1.1, 1.5])
    args = p.parse_args()
    if args.out is None:
        return print(table(*map(load, TRIED)))
    jobs = [
        (place, way, breath, at)
        for breath in args.breath
        for at in (PHASES if breath else PHASES[:1])
        for way in TRIED[args.split]
        for place in places(args.split)
        if not args.site or place.site in args.site
    ]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(attempt, *job) for job in jobs]):
            rows.append(done.result())
            print(json.dumps(rows[-1]), flush=True)
    save(args.out, rows, args.split)


if __name__ == "__main__":
    main()
