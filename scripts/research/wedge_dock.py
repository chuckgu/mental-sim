"""Sight-only control with the tool seated normal to the outer face.

The pivot is the entry, unlike the inner-normal access study. Rebuild the
specimen in the new tool coordinates and stop at the first open traverse.
This control is never counted as a completed policy or a second CT window.
"""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from drillbench.studio.laminar_window import disk
from . import wedge_passes as wp
from . import wedge_sight as sight
from . import wedge_study as study
from .wedge_cut import Motion, Track, Trial, Timeout
from .wedge_pose import Mount, Machine


def rotate(wedge):
    """Return the entry-centred specimen and its axes in the original frame."""
    outer, inner = wedge.normals
    up = np.array([0.0, 1.0, wedge.slopes[0, 1]])
    up /= np.linalg.norm(up)
    basis = np.column_stack((np.cross(up, outer), up, outer))
    local = basis.T @ inner
    if local[2] <= 0.15:
        raise ValueError("Outer normal grazes the inner face")
    dx, dy = np.degrees(np.arctan(-local[:2] / local[2]))
    depth = wedge.thickness * inner[2] / local[2]
    return replace(
        wedge,
        thickness=float(depth),
        outer_x_deg=0.0,
        outer_y_deg=0.0,
        inner_x_deg=float(dx),
        inner_y_deg=float(dy),
    ), basis


def geometry(wedge):
    sample, basis = rotate(wedge)
    shift = -sample.thickness * basis[:2, 2]
    # Alternative pivot. Keep the anatomical exit and move the entry instead.
    depth = float(wedge.thickness * basis[2, 2])
    entry = depth * basis[:2, 2]
    return dict(
        sample=asdict(sample),
        tilt_deg=math.degrees(math.acos(min(1.0, basis[2, 2]))),
        exit_xy_mm=shift.tolist(),
        shift_mm=float(np.linalg.norm(shift)),
        exit_in_window=bool(disk(*shift)),
        retarget_entry_xy_mm=entry.tolist(),
        retarget_depth_mm=depth,
        retarget_in_window=bool(disk(*entry)),
    )


def original_area(frame, wedge):
    """Open area still in the original capsule, projected back to the CT axes."""
    sample, basis = rotate(wedge)
    i, j = np.nonzero(frame.opened)
    x, y = frame.axes[0][i], frame.axes[1][j]
    _, z = sample.heights(x, y)
    centres = np.column_stack((x, y, z)) @ basis.T
    n = np.count_nonzero(disk(centres[:, 0], centres[:, 1]))
    # A column of unit area projects onto a patch of face area 1/cos(theta).
    return float(n * frame.h**2 * wedge.normals[1, 2] / sample.normals[1, 2])


def eligible(job):
    return job.group == "nominal" and study.correction(job)


def path(track):
    for m in track.passes():
        if m > wp.START + 0.05:
            yield m, 2.5
    for i in range(6):
        yield wp.level(i), 2.0
    yield -wp.LAST, 2.0


def first(arm, track, capture, ends=None):
    y = -1.5
    try:
        for m, feed in path(track):
            arm.go(Motion(track.pose(y, m), 1.0))
            y = -y
            arm.go(Motion(track.pose(y, m), feed))
            g = arm.world.grid
            if ends is not None:
                ends.append(dict(end_s=g.elapsed, margin_mm=m))
            capture.record(g, m, g.elapsed)
            if capture.frame.opened.any():
                return "opened"
    except Timeout:
        return "stalled"
    return "closed"


@lru_cache(maxsize=1)
def stamp():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def config(job):
    if not eligible(job):
        raise ValueError("Only one optical control per nominal site")
    return dict(
        job=asdict(job),
        physics=study.stamp(),
        passes=wp.stamp(),
        dock=stamp(),
        sight=sight.stamp(),
        seed=job.seed,
        pose=geometry(job.sample),
    )


def snapshot(root, job):
    return root / "dock" / "sight" / (job.key + ".npz")


def simulate(root, job):
    cfg = config(job)
    dest = root / "dock"
    old = study._read(dest, job, cfg)
    if old is not None:
        sight.load(snapshot(root, job), old["grid"])
        return False
    sample, _ = rotate(job.sample)
    arm = Trial(Machine(Mount(sample), h=1 / job.inverse_pitch), job.seed)
    track = Track(sample, "along")
    capture = sight.Capture()
    ends = []
    reason = first(arm, track, capture, ends)
    if reason == "stalled":
        # Retain an interrupted traverse as such. It is not a completed cut.
        g = arm.world.grid
        capture.record(g, 0.0, g.elapsed)
    motion = arm.record.read()
    row = arm.report(reason)
    row.update(trace=study.fingerprint(motion), readings=ends)
    sight.verify(capture.frame, row, motion)
    item = dict(
        input=cfg, results=dict(dock=row), grid=capture.save(snapshot(root, job))
    )
    study._write(dest, job, item, dict(dock=motion))
    return True


def read(root, job):
    """Read the single matched view without re-running the milling solver."""
    receipt, raw = study.paths(root / "dock", job)
    src = json.loads(receipt.read_text())
    if src["input"] != config(job):
        raise ValueError("Docking configuration changed")
    grid = sight.load(snapshot(root, job), src["grid"])
    with np.load(raw, allow_pickle=False) as a:
        motion = a["dock"]
    row = src["results"]["dock"]
    if (
        row["trace"] != study.fingerprint(motion)
        or not np.isfinite(motion).all()
        or (np.diff(motion[:, 3]) <= 0).any()
        or (np.diff(motion[:, 4]) < -1.0e-8).any()
    ):
        raise ValueError("Docking trace changed")
    sample, _ = rotate(job.sample)
    check = Track(sample, "along")
    ends = row["readings"]
    margins = [m for m, _ in path(check)]
    if [r["margin_mm"] for r in ends] != margins[: len(ends)]:
        raise ValueError("Unexpected docking path")
    if row["reason"] in ("opened", "closed") and (
        not ends
        or ends[-1]["end_s"] != grid.time_s
        or ends[-1]["margin_mm"] != grid.margin_mm
        or (row["reason"] == "opened") != bool(grid.opened.any())
        or (row["reason"] == "closed" and len(ends) != len(margins))
    ):
        raise ValueError("Wrong docking observation")
    # Confirm from the time series that the capture is from the first
    # completed traversal with open columns, not just any frame of equal area.
    opened = np.flatnonzero(motion[:, 4] > 0)
    times = np.array([r["end_s"] for r in ends])
    ix = np.searchsorted(motion[:, 3], times)
    if (
        np.any(ix >= len(motion))
        or not np.array_equal(motion[ix, 3], times)
        or np.any(motion[ix[:-1], 4] > 0)
        or (row["reason"] == "stalled" and np.any(motion[ix, 4] > 0))
        or row["first_s"] != (float(motion[opened[0], 3]) if len(opened) else None)
    ):
        raise ValueError("Invalid docking traversal times")
    sight.verify(grid, row, motion)
    return dict(
        **src["input"]["pose"],
        trace=row["trace"],
        reason=row["reason"],
        first_s=row["first_s"],
        original_mm2=original_area(grid, job.sample),
        sight=sight.measure(grid, sample),
    )


def run(data, root, workers):
    tasks = [j for j in study.jobs(data) if eligible(j)]
    study.schedule(root, workers, tasks, simulate)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = p.parse_args()
    run(study.windows("development"), study.ROOT, args.workers)


if __name__ == "__main__":
    main()
