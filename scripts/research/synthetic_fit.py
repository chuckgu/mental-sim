"""Generate an explicitly synthetic calibration exercise, using no clinical inputs."""

import csv
from random import Random
import sys

from drillbench.studio.calibrate import CHANNELS, COLUMNS
from drillbench.studio.core import Runtime
from drillbench.studio.rig import Rig

# Validation conditions intentionally differ from the fit cohort.
TRAIN = Rig(resistance=1.2, stiffness=1.2, flow=1.25)
VALIDATION = Rig(resistance=1.16, stiffness=1.15, flow=1.28)
NOISE = dict(force_n=0.015, cut_mm3=0.20, ligament_n=0.035, flow_au_s=0.15)
PLAN = (
    ("fit", "005", "rig_access", 0, TRAIN),
    ("fit", "034", "rig_access", 1, TRAIN),
    ("validation", "113", "rig_access", 1, VALIDATION),
    ("validation", "111", "rig_goal", 0, VALIDATION),
)


def main():
    rng = Random(401)
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(COLUMNS)
    e = Runtime()
    for i, (split, code, policy, lag, rig) in enumerate(PLAN):
        p = e.open(code, policy, lag)
        tape = [r["request"] for r in e.trace(p, 0)[1:]]
        truth = e.record(code, lag, rig, tape)
        for r in e.trace(truth, 0)[1:]:
            if r["step"] % 5 and not (r["ligament_load"] or r["step"] % 9 == 0):
                continue
            for field, sigma in NOISE.items():
                y = r[CHANNELS[field]]
                reading = round(max(0, y + rng.gauss(0, sigma)), 6)
                w.writerow(
                    (
                        "synthetic",
                        split,
                        f"demo{i + 1}",
                        code,
                        policy,
                        lag * 100,
                        r["step"],
                        field,
                        reading,
                        sigma,
                    )
                )


if __name__ == "__main__":
    main()
