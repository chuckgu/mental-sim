"""Assess coincident volume at a flute exit, before any fluid or bed dynamics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from drillbench.studio.capacity import subdivide
from drillbench.studio.cloud import release
from drillbench.studio.current import Chamber, SHAFT
from drillbench.studio.lamina import TOP, Experiment
from drillbench.studio.outlet import discharge, outlets, opening_ticks
from drillbench.studio.wet import record
from .crowding import issued


def test_sites(tape, points, n):
    g = tape.trial.world.grid
    b = Chamber(1 / n)
    s = tape.trial.samples
    tick = np.searchsorted(s["time_s"], points.time_s)
    cell = np.floor((points.position_mm - b.lower) / b.pitch)
    coord = b.lower + b.pitch * (cell + 0.5)
    rel = coord - (s["tip_mm"][tick] - TOP)
    cell = (
        np.floor((coord + TOP - g.lo) / g.h + 0.5)
        .astype(int)
        .clip(0, np.array(g.shape) - 1)
    )
    shaft = (np.linalg.norm(rel[:, :2], axis=1) < SHAFT) & (rel[:, 2] > 0)
    sphere = np.linalg.norm(rel, axis=1) < g.mill.radius
    bone = opening_ticks(tape)[tuple(cell.T)] > tick + 1
    if np.any(shaft | sphere | bone):
        raise RuntimeError("Invalid discharge position")
    return dict(
        pitch_mm=b.pitch,
        in_solid=int((shaft | sphere | bone).sum()),
        **issued(points, b, 0.60),
    )


def report():
    rows = []
    for width in (0.0, 3.0):
        tape = record(Experiment(width=width), capture=False)
        first = outlets(tape, release(tape.trial))
        for span in (0.0, 0.325, 0.65, 0.975):
            fingerprint = None
            for n in (3, 6, 9):
                source = subdivide(first, 1 / n)
                points = discharge(tape, source, span)
                for name in (
                    "time_s",
                    "velocity_mm_s",
                    "volume_mm3",
                    "phase",
                    "diameter_mm",
                    "density",
                ):
                    np.testing.assert_array_equal(
                        getattr(points, name), getattr(source, name)
                    )
                digest = sha256(np.ascontiguousarray(points.position_mm)).hexdigest()
                if fingerprint and fingerprint != digest:
                    raise RuntimeError(
                        "Changing fluid pitch changed discharge locations"
                    )
                fingerprint = digest
                rows.append(
                    dict(
                        path="sweep" if width else "narrow",
                        width_mm=span,
                        packets=len(source.time_s),
                        outlets=digest,
                        **test_sites(tape, points, n),
                    )
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        p.error("Output already exists")
    rows = report()
    with path.open("x") as f:
        json.dump(rows, f, allow_nan=False, indent=2)
        f.write("\n")
