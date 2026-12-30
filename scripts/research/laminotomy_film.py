"""Draw recorded l4-laminotomy/1 episodes again, lit the way an endoscope lights.

The policy saw a plainer picture. This runs the commands of its record once more
and draws every decision with endoscope.py. The pictures are kept only if each
command, measurement and signal comes out exactly as recorded.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import cv2 as cv
from scipy.spatial.transform import Rotation

from drillbench.studio.burr import STILL_RPM
from drillbench.studio.endoscope import Lens
from drillbench.studio.evaluation import FOLDER, lit
from drillbench.studio.eye import snapshot
from drillbench.studio.facies import powder
from drillbench.studio.laminotomy import Case, Command, Laminotomy, Report
from drillbench.studio.live import Motion
from drillbench.studio.mill_replay import surface
from drillbench.studio.occult import Control
from drillbench.studio.wet_replay import cannula, settlement
from drillbench.studio.wound import Lesion

from . import laminotomy_report as report
from . import laminotomy_study as study

WIDTH = 540


def hidden(record):
    case = record["hidden"]
    return Case(**dict(case, lesion=Lesion(**case["lesion"])))


def command(row):
    c = row["command"]
    arm, water = dict(c["arm"]), dict(c["water"])
    if arm["target_mm"] is not None:
        arm["target_mm"] = tuple(arm["target_mm"])
    water["mouth_mm"] = tuple(water["mouth_mm"])
    return Command(Motion(**arm), Control(**water), c["note"])


class View:
    """The present state of an episode through the lens of the replays."""

    def __init__(self, env):
        self.bath, self.eye = env.entry.bath, env._eye
        self.soft = env._phantom.scene()
        self.lens = Lens(self.bath.fluid.device)

    def __call__(self):
        b = self.bath
        world = b.tape.trial.world
        frame = world.frame()
        snap = snapshot(b)
        rot = Rotation.from_quat(frame.pose[-1, 3:]).as_matrix()
        tip = world.drive.tip.copy()
        bone = settlement(b.source, snap, surface(world.grid, frame))[0]
        tools = [
            (v @ rot.T + tip, faces, n @ rot.T, tags)
            for v, faces, n, tags in self.eye.tool[1:]
        ]
        picture, _ = self.lens.picture(
            [bone, *self.soft, *tools, cannula(b.motion.mouth)],
            self.eye.still[0],
            tip=tip,
            rot=rot,
            mill=world.grid.mill,
            turning=float(b.rotor()[1]) >= STILL_RPM,
            lamina=world.case.lamina,
            flesh=True,
            dust=powder(b.source, snap, self.lens.device),
            water=(b.source, snap),
            time_s=b.time_s,
        )
        return cv.resize(picture, (WIDTH, WIDTH), interpolation=cv.INTER_AREA)


def again(record, view=View):
    """Pictures of a record, one per decision, from the same commands."""
    env = Laminotomy(hidden(record))
    look = view(env)
    env.observe()
    film, seen = [], []
    rows = record["trace"]
    for k in range(len(record["seen"])):
        film.append(look())
        seen.append(env.fingerprint())
        if k + 1 < len(rows):
            env.step(command(rows[k + 1]))
    if rows[-1].get("report"):
        env.step(Report(**rows[-1]["report"]))
    body = json.loads(json.dumps(dict(trace=env.trace, seen=seen)))
    if report.steps(body) != report.steps(record):
        raise ValueError(
            f"{record['case']}-{record['policy']}: this code computes another episode"
        )
    return film


def draw(folder, name):
    label, _, policy = name.partition("-")
    record = json.loads((folder / f"{name}.json").read_text())
    if (record["case"], record["policy"]) != (label, policy):
        raise ValueError(f"{name}.json holds another episode")
    study.develop(lit(folder, label, policy), again(record))
    return name


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("episode", nargs="+", help="such as c02-careful")
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for name in pool.map(draw, [args.folder] * len(args.episode), args.episode):
            print(name, "drawn", flush=True)


if __name__ == "__main__":
    main()
