"""Paired unpowered insert motion and fluid balance after fixture preparation."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from drillbench.studio.hydraulics import Supply
from drillbench.studio.ligament import Contact
from drillbench.studio.window import ChamberInsert, prepare, SPAN, PARK_Z
from drillbench.studio.probe_path import (
    programme,
    PROBE_Y as PROBE_Y,
    PROBE_Z as PROBE_Z,
)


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
