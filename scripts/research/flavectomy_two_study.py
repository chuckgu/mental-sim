"""Main comparison for l4-flavectomy/2. Every policy meets every patient.

The patients are drawn as those of version 1, but in no order that gives one away. Two
in three have a band between the dura and the ligament. In half of each kind a small
artery bleeds against the water. It needs no graphics card.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import platform

import numpy as np
import scipy

from drillbench.exam import records
from drillbench.exam.courses import courses as shared
from drillbench.exam.records import digest, read, record  # noqa: F401, for rounds
from drillbench.studio.flavectomy import Report
from drillbench.studio.flavectomy_two import TASK, Case, FlavectomyTwo
from drillbench.studio.flavectomy_two_film import pack, still
from drillbench.studio.flavectomy_two_rules import measure
from drillbench.studio.rongeur import Band

from . import flavectomy_two_policy as policy
from .flavectomy_study import BAND, HIDDEN, ZERO_N, spread

# At the low end one still sees half of the light from 10 mm away, from 0.01 on hardly
# any. The first is a power of ten, for it spans more than one of them.
ARTERY = dict(leak_ml_s=(-2.4, -1.2), artery_cm=(60.0, 100.0))
SPLITS = dict(practice=("q", 24, [2027, 5]))  # label, patients, seed of the draw
MARK = ".f2"  # ends every label, as `.f` ends those of version 1


def draw(mark, n, source):
    """Label and hidden case. `source` is a seed or a generator of random numbers."""
    random = np.random.default_rng(source)
    bands = [Band(**b) for b in spread(random, BAND, n - n // 3)] + [None] * (n // 3)
    leaks = spread(random, ARTERY, (n + 1) // 2)
    hidden = spread(random, HIDDEN, n)
    zero = np.round(random.uniform(-ZERO_N, ZERO_N, (n, 3)), 4)
    seeds = random.integers(2**32, size=n)  # of what the tissue looks like
    for k, i in enumerate(random.permutation(n)):
        bleeds = leaks[i // 2] if i % 2 == 0 else {}
        if bleeds:
            bleeds = bleeds | dict(leak_ml_s=round(10 ** bleeds["leak_ml_s"], 4))
        off, seed = tuple(map(float, zero[i])), int(seeds[i])
        case = Case(**hidden[i], **bleeds, band=bands[i], zero_n=off, seed=seed)
        yield f"{mark}{k + 1:02d}{MARK}", case


def patients(split):
    return draw(*SPLITS[split])


def deed(command):
    """What a command does, without the policy's own words about it."""
    lens = getattr(command, "lens", "above")
    return command.velocity_mm_s, command.close, command.water_cm, lens


def copy(env):
    """What never changes is shared."""
    return deepcopy(env, {id(v): v for v in (env.view, env.below)})


def courses(case, group):
    """Every distinct course of events under these policies, as record and film."""
    crew = {name: make(case) for name, make in group.items()}
    for env, done in shared(FlavectomyTwo(case), crew, deed, Report, copy, still):
        for body, _ in done.values():
            body["summary"]["directives"] = measure(body["trace"])
        yield done, lambda stills, env=env: pack(env, stills)


def profile():
    """What a finished episode depends on. Unrelated new files do not count."""
    return dict(
        task=TASK,
        code=records.code(f"{__package__}.{Path(__file__).stem}"),
        limits=asdict(policy.Limits()),
        numpy=np.__version__,
        scipy=scipy.__version__,
        machine=platform.machine(),
    )


def run(folder, label, case, version, names=None):
    """All missing policies of one patient."""
    table = policy.policies()
    todo = [n for n in names or table if read(folder, label, n, version) is None]
    lines = []
    for done, film in courses(case, {n: table[n] for n in todo}) if todo else ():
        for name, (body, stills) in done.items():
            record(folder, label, case, name, version, body, done, film(stills))
            s = body["summary"]
            broken = [k for k, v in s["directives"].items() if v["broken"]]
            lines.append(
                f"{label} {name:10s} {s['verdict']:12s} {s['time_s']:5.1f} s"
                f" left {s['left_mm']:5.2f} mm, broke {', '.join(broken) or 'no rule'}"
            )
    return lines


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--split", choices=SPLITS, default="practice")
    p.add_argument("--case", nargs="*", help="labels such as q01.f2, or all")
    p.add_argument("--policy", nargs="*", choices=policy.policies(), help="as above")
    args = p.parse_args()
    cases = dict(patients(args.split))
    if unknown := sorted(set(args.case or ()) - set(cases)):
        p.error(f"no case {', '.join(unknown)} in {args.split}")
    args.folder.mkdir(parents=True, exist_ok=True)
    version = profile()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(run, args.folder, label, cases[label], version, args.policy)
            for label in args.case or cases
        ]
        for job in as_completed(jobs):
            print("\n".join(job.result()), flush=True)


if __name__ == "__main__":
    main()
