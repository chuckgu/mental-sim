"""Isolate the effect of initial slip on identical /2 mineral emissions."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from drillbench.studio.cloud import MINERAL
from drillbench.studio.lamina import RADIUS
from drillbench.studio.release_drag import AIR, SALINE, travel, horizontal
from drillbench.studio.wet import Experiment, irrigate
from drillbench.studio.wet_variation import VARIATIONS, vary


def distribution(distance, volume):
    """Quantiles of volume, independent of packet subdivisions."""
    x = np.asarray(distance, float)
    w = np.asarray(volume, float)
    if (
        x.shape != w.shape
        or x.ndim != 1
        or not (
            np.all(np.isfinite(x) & (x >= 0) & np.isfinite(w) & (w >= 0))
            and w.sum() > 0
        )
    ):
        raise ValueError("Invalid mineral measures")
    ids = np.argsort(x, kind="stable")
    total = w.sum()
    lo, hi = ids[np.searchsorted(np.cumsum(w[ids]), np.array([0.5, 0.95]) * total)]
    return dict(
        median_mm=float(x[lo]),
        p95_mm=float(x[hi]),
        above_one_cell=float(w[x > 1.0 / 3].sum() / total),
        above_one_head=float(w[x > 2.0 * RADIUS].sum() / total),
    )


def study():
    media = {"saline": SALINE, "air": AIR}
    samples = []
    for name, m in media.items():
        for d in [0.015, 0.035, 0.055, 0.125, 0.42]:
            for v in [280.0, 11000.0]:
                samples.append(
                    dict(
                        medium=name,
                        diameter_mm=d,
                        speed_mm_s=v,
                        gravity_off_mm=float(travel(v, d, m)),
                        horizontal_mm=horizontal(v, d, m),
                    )
                )
    rows = []
    for width in (0.0, 3.0):
        t = irrigate(Experiment(width=width), withdraw=True, capture=False).trial
        reference = None
        for tag in ("base", "slip-0.10", "slip-0.50", "slip-1.00"):
            setting = VARIATIONS[tag]
            p, work = vary(t, setting)
            keep = p.phase == MINERAL
            counts = p.volume_mm3[keep]
            if reference is None:
                reference = p
            for k in ("time_s", "phase", "diameter_mm", "position_mm", "volume_mm3"):
                if not np.array_equal(getattr(p, k), getattr(reference, k)):
                    raise ValueError("Release pairing")
            speed = np.linalg.norm(p.velocity_mm_s[keep], axis=1)
            rows.append(
                dict(
                    width_mm=width,
                    slip=setting.slip,
                    mineral_mm3=float(counts.sum()),
                    packets=len(counts),
                    work=work,
                    **{
                        name: distribution(
                            travel(speed, p.diameter_mm[keep], m), counts
                        )
                        for name, m in media.items()
                    },
                )
            )
    return dict(controls=samples, releases=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(study(), allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
