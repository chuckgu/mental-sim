"""Main comparison for cheek-vessels/1. Every robot meets every patient.

One patient after the other on one graphics card. A patient's skin is built once, and it
is as new for every robot.
"""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from drillbench.exam import records
from drillbench.exam.records import read, record
from drillbench.face.cheek import draw, patch
from drillbench.face.cheek_vessels import NM, TASK, Cheek, Report
from drillbench.skin import Laser

from . import cheek_policy as policy

SPLITS = dict(practice=("q", 16, [2027, 1]))  # label, patients, seed of the draw
MARK = ".v"  # ends every label


def patients(split):
    mark, n, source = SPLITS[split]
    return {f"{mark}{k + 1:02d}{MARK}": case for k, case in enumerate(draw(n, source))}


def profile():
    """What a finished episode depends on."""
    return dict(
        task=TASK,
        code=records.code(f"{__package__}.{Path(__file__).stem}"),
        rates=asdict(policy.RATES),
        numpy=np.__version__,
        machine=platform.machine(),
    )


class Watched:
    """An observation that remembers which pictures were asked for."""

    def __init__(self, seen, album):
        self._seen, self._album = seen, album

    def __getattr__(self, name):
        value = getattr(self._seen, name)
        if name in ("image", "heat"):
            print_ = sha256(np.ascontiguousarray(value).tobytes()).hexdigest()[:16]
            self._album.append([self._seen.time_s, name, print_])
        return value


def episode(case, robot, skin):
    """One robot with one patient, as a record keeps it."""
    skin.reset()
    env, album, report = Cheek(case, engine=skin), [], None
    seen = env.observe()
    while not env.done and report is None:
        command = robot.act(Watched(seen, album))
        if isinstance(command, Report):
            report = command
        else:
            seen = env.step(command)
    return dict(summary=env.result(report), trace=env.trace, seen=album)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--split", choices=SPLITS, default="practice")
    p.add_argument("--case", nargs="*", help="labels such as q01.v, or all")
    p.add_argument("--policy", nargs="*", choices=policy.POLICIES, help="as above")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cases = patients(args.split)
    if unknown := sorted(set(args.case or ()) - set(cases)):
        p.error(f"no case {', '.join(unknown)} in {args.split}")
    args.folder.mkdir(parents=True, exist_ok=True)
    version = profile()
    for label in args.case or cases:
        case, names = cases[label], args.policy or list(policy.POLICIES)
        todo = [n for n in names if read(args.folder, label, n, version) is None]
        if not todo:
            continue
        seed = case.seed % (1 << 30)
        skin = Laser(patch(case), wavelength_nm=NM, device=args.device, seed=seed)
        for name in todo:
            start = perf_counter()
            body = episode(case, policy.POLICIES[name](), skin)
            record(args.folder, label, case, name, version, body, [name])
            s = body["summary"]
            print(
                f"{label} {name:9s} {s['verdict']:11s} {s['time_s']:5.1f} s"
                f" closed {s['closed']:.2f} burnt {s['burnt_mm2']:3d} mm2"
                f" {s['shots']:2d} shots, took {perf_counter() - start:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
