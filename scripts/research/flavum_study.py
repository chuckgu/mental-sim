"""Displacement-controlled fragment lift. CPU only, no task or score."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from drillbench.studio.flavum import (
    Experiment,
    NOISE_N,
    Pull,
    STRESS_MPA,
    STRAIN,
    Tube,
)

LIMIT_MM = 8
PER_MM = 10
MEDIUM_N = 0.3


def crossing(trace, read, limit):
    """First rising crossing. Never extrapolate through an invisible period."""
    previous = None
    for row in trace:
        value = read(row)
        if value is None:
            previous = None
            continue
        if value >= limit:
            a = previous or row
            f = (limit - read(a)) / (value - read(a)) if previous else 0.0

            def lerp(name):
                if a[name] is None or row[name] is None:
                    return None
                return (
                    (1 - f) * np.asarray(a[name]) + f * np.asarray(row[name])
                ).tolist()

            return dict(
                bracket_mm=[a["travel_mm"], row["travel_mm"]],
                travel_mm=lerp("travel_mm"),
                lift_mm=lerp("lift_mm"),
                tension_n=lerp("tension_n"),
                wrist_noise_multiples=lerp("tension_n") / NOISE_N,
                apparent_px=lerp("apparent_px"),
                stress_mpa=lerp("stress_mpa"),
                strain=lerp("strain"),
            )
        previous = row
    return None


def first_axis(trace, key, limits):
    events = []
    for i, limit in enumerate(limits):
        hit = crossing(trace, lambda row: row[key][i], limit)
        if hit:
            events.append(dict(hit, axis=["axial", "hoop"][i]))
    return min(events, key=lambda r: r["travel_mm"], default=None)


def signals(trace):
    return dict(
        pixel_1=crossing(trace, lambda r: r["apparent_px"], 1),
        pixel_2=crossing(trace, lambda r: r["apparent_px"], 2),
        noise_1=crossing(trace, lambda r: r["tension_n"], NOISE_N),
        noise_3=crossing(trace, lambda r: r["tension_n"], 3 * NOISE_N),
    )


def pull_curve(tube, pull, stop_n):
    e = Experiment(tube, pull)
    x = e.baseline
    rows = []
    for j in range(PER_MM * LIMIT_MM + 1):
        travel = j / PER_MM
        x = e.solve(travel, x)
        r = e.observe(x, travel)
        if r["min_j"] <= 0 or r["residual_n"] >= 1e-8:
            raise ArithmeticError("Invalid volume or force imbalance")
        rows.append(r)
        if (
            r["tension_n"] >= stop_n
            or np.any(r["stress_mpa"] >= STRESS_MPA)
            or np.any(r["strain"] >= STRAIN)
        ):
            break
    return dict(
        pull=asdict(pull),
        refinement=tube.n,
        layer_mm=tube.thickness_mm / tube.n,
        in_plane_mm=0.25 / tube.n,
        element_count=len(tube.solid.base.cells),
        pressure_mpa=e.pressure,
        rest_mm=float(e.length),
        zero_inflation_mm=float(e.anchor[2] - (e.patch @ tube.solid.points)[2]),
        initial_pixels=e.image0.tolist(),
        stop_n=stop_n,
        signals=signals(rows),
        link=crossing(rows, lambda row: row["tension_n"], stop_n),
        stress=first_axis(rows, "stress_mpa", STRESS_MPA),
        strain=first_axis(rows, "strain", STRAIN),
        trace=rows,
    )


def representative():
    return dict(
        format="flavum-pull/1",
        axis_order=["axial", "hoop"],
        step_mm=1 / PER_MM,
        noise_n=NOISE_N,
        stress_mpa=STRESS_MPA.tolist(),
        strain=STRAIN.tolist(),
        curve=pull_curve(Tube(1), Pull(), MEDIUM_N),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = representative()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
