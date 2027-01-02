"""Robots of the program on the practice patients of cheek-vessels/1.

One patient after the other on one graphics card. A patient's skin is built once, and it
is as new for every robot. The evaluation is a sealed round (`cheek_exam.py`). What the
page plays is made from the records (`cheek_films.py`).
"""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from drillbench.engine import wp
from drillbench.exam import records
from drillbench.exam.records import read, record
from drillbench.face.cheek import Case, Spot, draw
from drillbench.face.cheek_vessels import TASK, Cheek, Report, Watched, machine

from . import cheek_policy as policy

PRACTICE = 16, [2027, 1]  # patients, seed of the draw
MARK = ".v"  # ends every label
ROUND = Path(__file__).resolve().parents[2] / "benchmarks/cheek-vessels.json"


def patient(hidden):
    """The case that a record or a table tells of."""
    spots = tuple(Spot(**s) for s in hidden["spots"])
    nests = tuple(map(tuple, hidden["nests"]))
    return Case(**hidden | dict(shade=tuple(hidden["shade"]), spots=spots, nests=nests))


def patients(practice=True):
    """Those to practise on, or those of the published round once it is over."""
    if practice:
        return {f"q{k + 1:02d}{MARK}": c for k, c in enumerate(draw(*PRACTICE))}
    table = json.loads(ROUND.read_text()) if ROUND.is_file() else {}
    if "key" not in table:
        raise ValueError("Nobody knows these patients before their round is over")
    return {label: patient(c) for label, c in table["cases"].items()}


def profile():
    """What a finished episode depends on."""
    return dict(
        task=TASK,
        code=records.code(f"{__package__}.{Path(__file__).stem}"),
        rates=json.loads(json.dumps(asdict(policy.RATES))),  # as it is read back
        numpy=np.__version__,
        scipy=scipy.__version__,
        machine=platform.machine(),
        warp=wp.__version__,
        device=wp.get_device().name,
    )


def meet(case, device="cuda:0"):
    """The patient as the referee has it, before anybody has done anything."""
    return Cheek(case, engine=machine(case, device))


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


def run(folder, label, case, version, names=None, device="cuda:0"):
    """These robots, or all, with one patient. Returns how many had not finished yet."""
    todo = [
        name
        for name in names or policy.POLICIES
        if read(folder, label, name, version) is None
    ]
    skin = meet(case, device).skin if todo else None
    for name in todo:
        start = perf_counter()
        body = episode(case, policy.POLICIES[name](), skin)
        record(folder, label, case, name, version, body, [name])
        s = body["summary"]
        print(
            f"{label} {name:9s} {s['verdict']:11s} {s['time_s']:5.1f} s"
            f" closed {s['closed']:.2f} burnt {s['worst']:.2f}"
            f" frozen {s['coldest']:.2f} {s['shots']:2d} shots,"
            f" took {perf_counter() - start:.0f} s",
            flush=True,
        )
    return len(todo)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--case", nargs="*", help="labels such as q01.v, or all")
    p.add_argument("--policy", nargs="*", choices=policy.POLICIES, help="as above")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cases = patients()
    if unknown := sorted(set(args.case or ()) - set(cases)):
        p.error(f"no case {', '.join(unknown)}")
    args.folder.mkdir(parents=True, exist_ok=True)
    version = profile()
    for label in args.case or cases:
        run(args.folder, label, cases[label], version, args.policy, args.device)


if __name__ == "__main__":
    main()
