"""Estimate inner-wall height on the same direction of travel.

The CT determines the longitudinal slope. Only the noisy wrist and encoder
stream determine the last pass. All coefficients are development assumptions.
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import os

import numpy as np

from . import wedge_study as study
from . import wedge_sight as sight
from .wedge_cut import Archive, DT, Motion, Timeout, Track, Trial
from .wedge_pose import Machine, Mount

START = 1.35
STEP = 0.30
PASSES = 14
LAST = 0.45
DROP = 0.90
LIFT_BELOW = 0.45  # force ratio, independent of the final depth in millimetres


@dataclass(frozen=True)
class Reading:
    end_s: float
    mean_s: float
    force_n: float
    n: int

    def measured(self, drift_n_s):
        # The mean of a linear drift is its value at the sample centroid.
        return self.force_n + drift_n_s * self.mean_s


class Axial(Archive):
    """Reuse the sensor and clock of Trial. Keep only the current traverse."""

    def __init__(self, seed):
        super().__init__(seed)
        self.clock = 0
        self.cutoff = None
        self.selected = []

    def begin(self):
        self.cutoff = self.clock

    def read(self, packet):
        p = super().read(packet)
        # The first complete 100 ms packet is the turn. Drop it as well as
        # samples within 0.15 mm of either end of the 3 mm travel.
        if self.cutoff is not None and self.clock > self.cutoff:
            k = np.flatnonzero(np.abs(p[:, 1]) < 1.35)
            if len(k):
                self.selected.append((self.clock + 1 + k, p[k, 5]))
        self.clock += len(p)
        return p

    def finish(self):
        self.cutoff = None
        if not self.selected:
            raise ValueError("No central wrist samples")
        indices, forces = (np.concatenate(v) for v in zip(*self.selected))
        self.selected.clear()
        return Reading(
            self.clock * DT,
            float(indices.mean() * DT),
            float(forces.mean()),
            len(indices),
        )


@dataclass(frozen=True)
class Drop:
    ratio: float
    depth_mm: float


def detect(readings, drift_n_s):
    """Compare k with k-2, never with the preceding opposite direction."""
    if len(readings) < 3:
        return None
    old, new = (readings[i].measured(drift_n_s) for i in (-3, -1))
    # Under drift this is a signed signal. Preserve the strict comparison
    # before division and report nonpositive reference loads separately.
    if old == 0.0 or new >= DROP * old:
        return None
    q = new / old
    return Drop(q, float(np.clip(0.13 + 0.60 * (0.79 - q), 0.02, 0.32)))


def _withdraw(hit, guarded):
    return guarded and hit is not None and hit.ratio < LIFT_BELOW


def level(k):
    return START - k * STEP


def _traverse(arm, track, y, height, feed, sense=False):
    arm.go(Motion(track.pose(y, height), 1.0))
    if sense:
        arm.archive.begin()
    arm.go(Motion(track.pose(-y, height), feed))
    if sense:
        return arm.archive.finish()


def compare(root, track, variants, *, trace=None, observe=None):
    """Identical plant and noise until drift changes the commanded motion."""
    if track.mode != "along":
        raise ValueError("Expected the longitudinal CT slope")
    pending = dict(variants)
    out = {}
    readings = []
    y = -1.5

    def save(arm, key, reason, hit=None):
        row = arm.report(reason)
        end = readings[-1].end_s if hit else None
        skip = _withdraw(hit, key == "guard")
        row.update(
            drift_n_s=variants[key],
            readings=[asdict(r) for r in readings],
            alarm_s=end,
            packet_s=end,
            pass_ratio=hit.ratio if hit else None,
            reset_mm=level(len(readings) - 1) + hit.depth_mm
            if hit and not skip
            else None,
            lift_early=skip,
        )
        out[key] = row
        if trace is not None:
            trace(key, arm.record.read())

    def lift(arm):
        arm.go(Motion(arm.tip + [0.0, 0.0, 2.0], 6.5))

    try:
        # From 1.50 to 1.35 is a short lead-in. All further layers are 0.30.
        for margin in track.passes():
            if margin > START + 0.05:
                _traverse(root, track, y, margin, 2.5)
                y = -y
        for k in range(PASSES):
            margin = level(k)
            readings.append(_traverse(root, track, y, margin, 2.0, True))
            if observe is not None and "passes" in pending:
                observe(root, margin)
            y = -y
            for key, drift in list(pending.items()):
                hit = detect(readings, drift)
                if hit is None:
                    continue
                branch = root.fork()
                reason = "pass_drop"
                try:
                    if _withdraw(hit, key == "guard"):
                        reason = "pass_lift"
                    else:
                        final = margin - (LAST - hit.depth_mm)
                        _traverse(branch, track, y, final, 2.0)
                        if observe is not None and key == "passes":
                            observe(branch, final)
                    lift(branch)
                except Timeout:
                    reason = "stalled"
                save(branch, key, reason, hit)
                del pending[key]
            if not pending:
                return out
        lift(root)
        reason = "no_drop"
    except Timeout:
        reason = "stalled"
    for key in pending:
        save(root, key, reason)
    return out


def verify(row, drift, *, guard=False):
    """Reconstruct the first allowed decision from the public pass readings."""
    readings = [Reading(**d) for d in row["readings"]]
    if row["drift_n_s"] != drift or len(readings) > PASSES:
        raise ValueError("Unexpected pass conditions")
    hit = None
    previous = 0.0
    for i, r in enumerate(readings):
        if (
            hit is not None
            or not previous < r.mean_s <= r.end_s
            or r.n < 1
            or not np.isfinite(r.force_n)
        ):
            raise ValueError("Invalid or late pass observation")
        previous = r.end_s
        hit = detect(readings[: i + 1], drift)
    t = previous if hit else None
    skip = _withdraw(hit, guard)
    if (
        row["alarm_s"] != t
        or row["packet_s"] != t
        or row["pass_ratio"] != (hit.ratio if hit else None)
        or row["lift_early"] != skip
        or row["reset_mm"]
        != (level(len(readings) - 1) + hit.depth_mm if hit and not skip else None)
        or (
            row["reason"] not in ("stalled", "stem")
            and (row["reason"] == "pass_lift") != skip
        )
        or (row["reason"] == "no_drop" and (hit or len(readings) != PASSES))
        or (row["reason"] == "pass_drop" and hit is None)
    ):
        raise ValueError("Inconsistent same-direction decision")


def rates(job):
    if not study.correction(job):
        return {}
    out = {"passes": 0.0}
    if job.group == "nominal" and job.site[:3] in study.SPLITS["development"]:
        for d in (10, 30):
            out[f"passes_m{d}"] = -d / 1000
            out[f"passes_p{d}"] = d / 1000
    return out


def variants(job):
    """Keep both same-direction policies at zero drift on the same controls."""
    base = rates(job)
    return dict(base, guard=0.0) if base else {}


@lru_cache(maxsize=1)
def stamp():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def config(job):
    return dict(
        job=asdict(job),
        seed=job.seed,
        physics=study.stamp(),
        policy=stamp(),
        rates=variants(job),
    )


def snapshot(root, job):
    return root / "sight" / (job.key + ".npz")


def simulate(root, job):
    dest = root / "passes"
    cfg = config(job)
    if not cfg["rates"]:
        raise ValueError("Unpaired same-direction case")
    old = study._read(dest, job, cfg)
    capture = sight.Capture() if job.group == "nominal" else None
    if old is not None:
        if capture is not None:
            sight.load(snapshot(root, job), old["grid"])
        return False
    m = Mount(job.sample, error=job.offset)
    arm = Trial(Machine(m, h=1 / job.inverse_pitch), job.seed)
    arm.archive = Axial(job.seed)
    traces = {}

    def record(branch, level):
        g = branch.world.grid
        capture.record(g, level, g.elapsed)

    branches = compare(
        arm,
        Track(job.sample, "along"),
        cfg["rates"],
        trace=traces.__setitem__,
        observe=record if capture is not None else None,
    )
    if branches.keys() != cfg["rates"].keys():
        raise ValueError("Missing reference drift")
    for name, r in branches.items():
        verify(r, cfg["rates"][name], guard=name == "guard")
        r["trace"] = study.fingerprint(traces[name])
    receipt = dict(input=cfg, angle_deg=m.turn_deg, results=branches)
    if capture is not None:
        if capture.frame is None:
            record(arm, START)
        sight.verify(capture.frame, branches["passes"], traces["passes"])
        receipt["grid"] = capture.save(snapshot(root, job))
    study._write(dest, job, receipt, traces)
    return True


def run(data, root, workers, groups=("nominal", "offset")):
    tasks = [j for j in study.jobs(data) if j.group in groups and rates(j)]
    study.schedule(root, workers, tasks, simulate)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--split", choices=study.SPLITS, default="development")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    p.add_argument(
        "--groups",
        nargs="+",
        choices=("nominal", "offset"),
        default=["nominal", "offset"],
    )
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run(study.windows(args.split), args.root, args.workers, args.groups)


if __name__ == "__main__":
    main()
