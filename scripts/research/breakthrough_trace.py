"""Recover the omitted 500 Hz sensor records from the primary breathing runs.

Do not move the robot by the marker. This experiment changes only what a
watcher can see. The existing policy and the counterfactual at first opening
come from the published archive. All arrays except the robot channels and
delayed, noisy marker readings are for the referee only.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.laminotomy import PLAN, Report
from .breath_study import ArmRun, Gate, design, label


DEVELOP = ("p05.2", "p08.2")
EVALUATE = ("p01.2", "p03.2")
BASE = Path(__file__).resolve().parents[2] / "benchmarks/breath.json"
HZ = 500
FRAMES = 30
DELAY = 50  # 100 ms in wrist samples
CHANNELS = ("x", "y", "z", "fx", "fy", "fz", "power")
READINGS = (
    "outcome",
    "time_s",
    "first_s",
    "opened_mm2",
    "deepest_mm",
    "first_dura_s",
    "first_ligament_s",
)


def selected(split):
    if split not in ("develop", "evaluate"):
        raise ValueError("Expect either develop or evaluate")
    cases = DEVELOP if split == "develop" else EVALUATE
    return [j for j in design("primary") if j.case in cases]


def references():
    data = json.loads(BASE.read_text())
    records = data["rows"][: data["groups"]["primary"]]
    table = {}
    for job, record in zip(design("primary"), records, strict=True):
        r = dict(zip(data["columns"], record, strict=True))
        if asdict(job) != {k: r[k] for k in asdict(job)}:
            raise ValueError("Different primary job order")
        table[job] = r
    return table


def check_against(row, reference):
    """Compare to the published nine significant figures, including nulls."""
    for k in READINGS:
        a, b = row[k], reference[k]
        if a == b:
            continue
        if (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and float(f"{a:.9g}") == b
        ):
            continue
        raise ValueError(f"Different {k}: {a} vs {b}")


def seed_for(job):
    # Separate from the wrist RNG. Same exposure noise when a run branches.
    return 55000 + list(design("primary")).index(job)


def exposures(time, displacement, seed):
    frames = np.arange(int(time[-1] * FRAMES + 1.0e-8) + 1)
    exact = np.interp(frames / FRAMES, np.r_[0.0, time], np.r_[0.0, displacement])
    return exact + np.random.default_rng(seed).normal(0.0, 0.05, len(frames))


def velocity(marker_mm, n):
    """Slope over ten received optical positions. No estimate until then."""
    at = (np.arange(1, n + 1) - DELAY) * FRAMES // HZ
    v = np.zeros(n)
    mask = at >= 9
    if mask.any():
        t = np.arange(10) - 4.5
        w = t * FRAMES / (t @ t)
        slopes = np.convolve(marker_mm, w[::-1], mode="valid")
        v[mask] = slopes[at[mask] - 9]
    return v


class Recording(ArmRun):
    """Keep ArmRun's *observations* and truth in separate arrays."""

    def __init__(self, job):
        if job.delay is not None or job.grid != 3 or job.dt != 0.002:
            raise ValueError("Only the original primary trajectory can be paired")
        super().__init__(job)
        self.replay = None  # no recoil checkpoint or mechanical fork is needed
        self.blocks = []
        self.ref = []

    def _referee(self, r):
        super()._referee(r)
        s = r.tick.sample
        self.ref.append(
            (
                s.cut.time_s,
                r.bone_mm,
                TOP[2] + RADIUS - s.tip_mm[2] - self._case.thickness_mm,
            )
        )

    def step(self, motion):
        obs = super().step(motion)
        # Rounded encoder and noisy wrist delivered by Laminotomy._arm.
        self.blocks.append(obs.arm[:, [0, 1, 2, 3, 4, 5, 7]])
        return obs

    def capture(self):
        t, b, d = np.asarray(self.ref).T
        arm = np.vstack(self.blocks)
        at = np.arange(1, len(arm) + 1) / HZ
        i = np.searchsorted(t, at - 1.0e-9)
        if i[-1] != len(t) - 1 or not np.allclose(t[i], at, rtol=0.0, atol=1.0e-9):
            raise ValueError("Lost a clock tick")
        return dict(
            arm=arm,
            marker_mm=exposures(t, b, seed_for(self.job)),
            depth_mm=d[i],
            peak_mm=np.maximum.accumulate(d)[i],
        )


def capture(job, reference, path, *, recorder=None, observe=None, extra=None):
    path = Path(path)
    if path.is_file():
        read(path, job, reference)
        return "cached"
    run = (recorder or Recording)(job)
    policy = Gate()
    o = run.observe()
    end = "timeout"
    while o.time_s < PLAN.limit_s - 1.0e-8:
        cmd = policy(o)
        if isinstance(cmd, Report):
            end = cmd.outcome
            break
        o = run.step(cmd.arm)
        if observe is not None:
            observe(run)
    state = run.record(policy, end)
    state.update(
        zip(("first_dura_s", "first_ligament_s"), state["gaps_s"], strict=True)
    )
    check_against(state, reference)
    sample = run.capture()
    meta = dict(job=asdict(job), **{k: state[k] for k in READINGS}, version=1)
    if extra is not None:
        meta = dict(**meta, **extra(run, sample))
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, meta=json.dumps(meta, allow_nan=False), **sample)
    read(tmp, job, reference)
    tmp.replace(path)
    return "matched"


def read(path, job, reference):
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(str(f["meta"]))
        if info["version"] != 1 or info["job"] != asdict(job):
            raise ValueError("Mismatched trace")
        check_against(info, reference)
        n = round(info["time_s"] * HZ)
        arrays = {k: f[k] for k in ("arm", "depth_mm", "marker_mm", "peak_mm")}
    shapes = dict(
        arm=(n, len(CHANNELS)),
        depth_mm=(n,),
        marker_mm=(n * FRAMES // HZ + 1,),
        peak_mm=(n,),
    )
    if any(v.shape != shapes[k] or not np.isfinite(v).all() for k, v in arrays.items()):
        raise ValueError("Incomplete sensor stream")
    if arrays["peak_mm"][-1] != info["deepest_mm"]:
        raise ValueError("Incomplete depth record")
    return info, arrays


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    # Held-out signals are written by breakthrough_response together with
    # the physical withdrawal. Never spend a second run to recover them.
    parser.add_argument("split", choices=("develop",))
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    jobs = selected(args.split)
    reference = references()
    folder = args.folder / args.split
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        jobs_by_future = {
            pool.submit(capture, j, reference[j], folder / (label(j) + ".npz")): j
            for j in jobs
        }
        for i, future in enumerate(as_completed(jobs_by_future), 1):
            print(
                i, len(jobs), label(jobs_by_future[future]), future.result(), flush=True
            )


if __name__ == "__main__":
    main()
