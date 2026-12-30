"""Run the three-axis solid reference and boundary sensitivities on CPU only."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
from drillbench.studio.thermometry import Electrode
from .thermal_coupon import pulse, slab, comparison, REFERENCE_DEPTHS, REFERENCE_TIMES


def plan():
    for n in (3, 6):
        for t in REFERENCE_DEPTHS:
            yield "reference", dict(duration_s=t, n=n)
        for w in (10.0, 40.0):
            yield "power", dict(duration_s=2.0 if w == 10.0 else 1.0, nominal_w=w, n=n)
        for h, cover in ((9000.0, True), (500.0, False), (9000.0, False)):
            for w in (10.0, 20.0, 40.0):
                yield (
                    "cooling",
                    dict(
                        duration_s=2.0 if w == 10.0 else 1.0,
                        nominal_w=w,
                        n=n,
                        h=h,
                        covered=cover,
                    ),
                )
        yield "time", dict(duration_s=1.0, n=n, step_s=0.0005)
        yield "tail", dict(duration_s=1.0, n=n, relax_s=0.002)
    yield "domain", dict(duration_s=1.0, n=3, half_width_mm=8.0, thickness_mm=9.0)
    for name, values in (("share", (0.20, 0.50)), ("penetration_mm", (0.30, 1.20))):
        for x in values:
            yield (
                "sensitivity",
                dict(duration_s=1.0, n=6, tip=replace(Electrode(), **{name: x})),
            )
    for temp in (20.0, 32.0):
        yield "sensitivity", dict(duration_s=1.0, n=6, bath_c=temp)


def compute(item):
    label, args = item
    r = pulse(**args)
    if label != "sensitivity":
        r["comparison"] = comparison(r)
    print(
        label,
        r["pitch_mm"],
        r["nominal_w"],
        r["duration_s"],
        round(r["omega_mm"], 4),
        round(r["dose_mm"], 4),
        r.get("comparison", {}).get("within"),
        flush=True,
    )
    return dict(series=label, **r)


def run(workers):
    if workers == 1:
        records = list(map(compute, plan()))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            records = list(pool.map(compute, plan()))
    steps = [
        slab(dx, dt, duration_s=t)
        for dx in (1 / 3, 1 / 6, 1 / 12, 0.05, 0.025)
        for dt in (0.001, 0.0005)
        for t in (0.25, 1.0)
    ]
    if (
        max([s["energy_relative"] for s in steps] + [r["relative"] for r in records])
        > 1.0e-6
    ):
        raise RuntimeError("Coupon energy ledger")
    return dict(
        reference_depth_mm=REFERENCE_DEPTHS,
        reference_time_s=REFERENCE_TIMES,
        method="cartesian-finite-volume/1",
        step=steps,
        pulses=records,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    report = run(args.workers)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
