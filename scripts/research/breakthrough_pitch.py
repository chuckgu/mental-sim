"""Does the first opening still unload the arm and increase power at 1/4 mm?

Use eight development pairs. The 1/3 mm side is read, never run again.
The exact simulated wrist noise is removed only in this mechanical audit.
These observations never enter detector selection or evaluation.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drillbench.studio.laminotomy import FORCE_SD_N, PLAN, Report
from .breath_study import ArmRun, Gate, practice_cases, label
from .breakthrough_trace import read, references, selected


def pairs():
    return [
        j
        for j in selected("develop")
        if j.size == 1.1 and j.phase in (0, 4) and j.k is not None
    ]


def refine(job):
    if job not in pairs():
        raise ValueError("Not a preselected development pair")
    return SimpleNamespace(**{**asdict(job), "grid": 4})


def wall(arm, first, seed):
    """Pairs of readings on either side of the first opening, centres 4 ms apart."""
    if first is None:
        return None
    t = round(first * 1e6)
    i = (t + 1999) // 2000 - 1
    if i < 14 or i + 15 >= len(arm):
        raise ValueError("Need a complete 60 ms transient")
    # The saved trace is already the noisy robot view. For this audit only,
    # cancel the replayable 3-axis noise in Laminotomy._arm, not the plate.
    ids = np.arange(i - 14, i + 16)
    force = arm[ids, 5].copy()
    power = arm[ids, 6]
    for packet in np.unique(ids // 50):
        rng = np.random.default_rng((seed, int(packet + 1) * 100000))
        noise = rng.normal(0.0, FORCE_SD_N, (50, 3))
        take = ids // 50 == packet
        force[take] -= noise[ids[take] % 50, 2]
    return dict(
        first_s=t / 1.0e6,
        offset_us=(i + 1) * 2000 - t,
        before_n=float(force[13:15].mean()),
        after_n=float(force[15:17].mean()),
        before_w=float(power[13:15].mean()),
        after_w=float(power[15:17].mean()),
        axial_n=force.tolist(),
        power_w=power.tolist(),
    )


def finer(job):
    run = ArmRun(refine(job))
    o = run.observe()
    chunks = []
    policy = Gate()
    while o.time_s < PLAN.limit_s - 1.0e-8:
        motion = policy(o)
        if isinstance(motion, Report):
            break
        o = run.step(motion.arm)
        chunks.append(o.arm[:, [0, 1, 2, 3, 4, 5, 7]])
        if run.at_open is not None and o.time_s >= run.at_open + 0.032:
            break
    return wall(np.vstack(chunks), run.at_open, run._case.seed)


def pair(folder, job, ref):
    path = folder / "pitch" / (label(job) + ".json")
    if path.exists():
        if json.loads(path.read_text())["job"] != asdict(job):
            raise ValueError("Different development condition")
        return "cached"
    info, record = read(folder / "develop" / (label(job) + ".npz"), job, ref)
    a = wall(record["arm"], info["first_s"], practice_cases()[job.case].seed)
    b = finer(job)
    result = dict(job=asdict(job), third=a, quarter=b)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)
    return "paired" if a and b else "opening missing"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    (args.folder / "pitch").mkdir(parents=True, exist_ok=True)
    refs = references()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        jobs = {pool.submit(pair, args.folder, j, refs[j]): j for j in pairs()}
        for i, f in enumerate(as_completed(jobs), 1):
            print(i, len(jobs), label(jobs[f]), f.result(), flush=True)


if __name__ == "__main__":
    main()
