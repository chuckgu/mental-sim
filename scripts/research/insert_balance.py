"""Paired unpowered insert motion and fluid balance after fixture preparation."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from drillbench.studio.hydraulics import Supply
from drillbench.studio.ligament import Contact, SITE_Z
from drillbench.studio.window import ChamberInsert, prepare, SPAN, PARK_Z

PROBE_Y = -1.38
PROBE_Z = SITE_Z + 0.82


def programme(incise, dt, *, hold_s=1.0):
    """Straight segments in the certified through corridor, with exchange above the block."""
    local = "blade" if incise else "sham"
    here = (0.0, -SPAN, PARK_Z)
    for mode, label, y, z, duration in (
        (local, "approach", -SPAN, SITE_Z, 0.85),
        (local, "traverse", SPAN, SITE_Z, 0.55),
        (local, "withdraw", SPAN, PARK_Z, 0.85),
        ("probe", "exchange", PROBE_Y, PARK_Z, 0.5),
        ("probe", "lower", PROBE_Y, PROBE_Z, 0.75),
        ("probe", "contact", PROBE_Y, PROBE_Z, hold_s),
        ("probe", "lift", PROBE_Y, PARK_Z, 0.75),
        ("probe", "inspect", PROBE_Y, PARK_Z, 0.5),
    ):
        end = (0.0, y, z)
        n = round(duration / dt)
        if n <= 0 or not math.isclose(n * dt, duration, abs_tol=1e-12):
            raise ValueError("Segment does not fit the clock")
        for j in range(1, n + 1):
            pos = (
                end
                if j == n
                else tuple(u + (v - u) * (j / n) for u, v in zip(here, end))
            )
            yield label, Contact(pos, mode), j == n
        here = end


def control(fixture, incise):
    tip = Contact((0.0, -SPAN, PARK_Z), "blade" if incise else "sham")
    w = ChamberInsert(fixture, initial=tip)
    feed = Supply()
    digest = hashlib.sha256()
    markers = []
    for label, tip, last in programme(incise, w.dt):
        w.move(tip, feed)
        digest.update(np.asarray((*tip.tip_mm, tip.radius_mm), "<f8").tobytes())
        if last:
            r = w.report()
            markers.append(
                dict(
                    label=label,
                    time_s=r["time_s"],
                    gaps=r["gaps"],
                    blood_ml=r["blood_ml"],
                    rgb=r["rgb"],
                    open_ends=w.water.areas[5:].tolist(),
                )
            )
            print(
                ("blade" if incise else "sham"),
                label,
                r["time_s"],
                r["blood_ml"],
                r["blood_error"],
                r["rgb"][1],
                flush=True,
            )
    r = w.report()
    if r["gaps"] != (2 if incise else 0) or (r["blood_ml"] > 0) != incise:
        raise RuntimeError("Unexpected perfusion after the incision control")
    return dict(
        cut=incise,
        movement=digest.hexdigest(),
        samples=markers,
        summary=r,
        supply=asdict(feed),
        dt_s=w.dt,
    )


def controls(fixture):
    paired = [control(fixture, k) for k in (False, True)]
    if paired[0]["movement"] != paired[1]["movement"]:
        raise RuntimeError("Inconsistent tool trajectories")
    return dict(
        protocol="unpowered-insert/1",
        preparation=fixture.report,
        gap_mm=fixture.gap_mm,
        trials=paired,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    data = controls(prepare())
    with opts.out.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
