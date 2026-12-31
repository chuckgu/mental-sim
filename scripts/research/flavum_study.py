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


# Force is projected on the prescribed pull direction, not rectified.
# 50 independent 2 ms samples per 0.1 s in l4-laminotomy/1.
STRENGTHS_N = (0.03, MEDIUM_N, 3.0)
STEPS = (100, 1000)
BIASES_MN = (0, 20)
DELAY_S = {"pixel_2": 0.3, "force_1000_0": 1.0, "force_1000_20": 1.0}


def force_limit(mean_ms, bias_mn):
    """Three standard deviations of the mean plus an opposing, fixed offset."""
    if mean_ms not in STEPS or bias_mn not in BIASES_MN:
        raise ValueError("Unsupported sensor condition")
    return float(3 * NOISE_N / np.sqrt(mean_ms / 2) + bias_mn / 1000)


def readouts(trace):
    hits = {
        key: crossing(trace, lambda row: row["apparent_px"], px)
        for px, key in ((1, "pixel_1"), (2, "pixel_2"))
    }
    for ms in STEPS:
        for bias in BIASES_MN:
            hits[f"force_{ms}_{bias}"] = crossing(
                trace, lambda row: row["along_n"], force_limit(ms, bias)
            )
    return hits


def outcome(trace, breaking_n):
    """Compare onset brackets, censoring signals once either structure reaches its limit."""
    candidates = dict(
        link=crossing(trace, lambda row: row["tension_n"], breaking_n),
        stress=first_axis(trace, "stress_mpa", STRESS_MPA),
        strain=first_axis(trace, "strain", STRAIN),
    )
    events = [(name, hit) for name, hit in candidates.items() if hit is not None]
    events.sort(key=lambda item: item[1]["travel_mm"])
    first, end = events[0] if events else ("unreached", None)
    if len(events) > 1 and events[1][1]["bracket_mm"] == end["bracket_mm"]:
        first = "same_interval"
    # Distinguish no damage within the prescribed travel from no advance notice.
    stop = end or trace[-1]
    boundary = end["bracket_mm"][0] if end else stop["travel_mm"]
    hits = readouts(trace)
    before = {
        key: bool(
            hit
            and hit["bracket_mm"][1] <= boundary
            and hit["travel_mm"] < stop["travel_mm"]
        )
        for key, hit in hits.items()
    }
    lift = {r["travel_mm"]: r["lift_mm"] for r in trace}
    window = {}
    for key, delay in DELAY_S.items():
        if not before[key]:
            window[key] = None
            continue
        h = hits[key]
        gap = stop["lift_mm"] - h["lift_mm"]
        # A conservative value in addition to the interpolated one.
        lower = lift[boundary] - lift[h["bracket_mm"][1]]
        window[key] = dict(
            margin_mm=gap,
            speed_mm_s=gap / delay,
            bracket_margin_mm=lower,
            lower_bound=end is None,
        )
    return dict(
        strength_n=breaking_n, first=first, onset=end, before=before, window=window
    )


def design():
    for n in (1, 2):
        for angle in (0.0, 45.0):
            for width in (0.5, 1.0, 2.0):
                yield n, Pull(angle_deg=angle, width_mm=width)


def observations(curve, strengths):
    """One physical pull up to the first wall limit or the last assumed link load."""
    rows = curve["trace"]
    seen = readouts(rows)
    along = np.array([row["along_n"] for row in rows])
    travel = np.array([row["travel_mm"] for row in rows])
    for hit in seen.values():
        if hit is not None:
            hit["along_n"] = float(np.interp(hit["travel_mm"], travel, along))
    return dict(readouts=seen, assumptions=[outcome(rows, w) for w in strengths])


def assemble(curves, low):
    """Retain the published reference prefix without solving any path twice."""
    plan = list(design())
    for (n, pull), curve in zip(
        plan + [(1, Pull(head_cm=3.0))], [*curves, low], strict=True
    ):
        if curve["refinement"] != n or curve["pull"] != asdict(pull):
            raise ValueError("Wrong mesh, path or pressure")
        rows = curve["trace"]
        stop_n = MEDIUM_N if curve is low else max(STRENGTHS_N)
        if curve["stop_n"] != stop_n or any(
            r["travel_mm"] != j / PER_MM for j, r in enumerate(rows)
        ):
            raise ValueError("Wrong break load or sample sequence")
        if any(r["residual_n"] >= 1.0e-8 or r["min_j"] <= 0 for r in rows):
            raise ValueError("Unbalanced traction trace")
        if not all(b["lift_mm"] > a["lift_mm"] for a, b in zip(rows, rows[1:])):
            raise ValueError("Speed conversion requires increasing dural lift")
        stopped = outcome(rows, stop_n)
        if stopped["onset"] is None:
            if rows[-1]["travel_mm"] != LIMIT_MM:
                raise ValueError("Premature end of curve")
        elif rows[-1]["travel_mm"] != stopped["onset"]["bracket_mm"][1]:
            raise ValueError("Continued beyond a failure bracket")
    ref = curves[1]
    end = outcome(ref["trace"], MEDIUM_N)["onset"]
    prefix = [r for r in ref["trace"] if r["travel_mm"] <= end["bracket_mm"][1]]
    control = dict(
        ref,
        trace=prefix,
        stop_n=MEDIUM_N,
        signals=signals(prefix),
        link=crossing(prefix, lambda row: row["tension_n"], MEDIUM_N),
        stress=first_axis(prefix, "stress_mpa", STRESS_MPA),
        strain=first_axis(prefix, "strain", STRAIN),
    )
    return dict(
        representative(control),
        sample_period_ms=2,
        delays_s=DELAY_S,
        curves=[dict(curve, **observations(curve, STRENGTHS_N)) for curve in curves],
        low_head=dict(low, **observations(low, [MEDIUM_N])),
    )


def full_study():
    curves = [pull_curve(Tube(n), p, max(STRENGTHS_N)) for n, p in design()]
    return assemble(curves, pull_curve(Tube(), Pull(head_cm=3.0), MEDIUM_N))


def representative(curve=None):
    return dict(
        format="flavum-pull/1",
        axis_order=["axial", "hoop"],
        step_mm=1 / PER_MM,
        noise_n=NOISE_N,
        stress_mpa=STRESS_MPA.tolist(),
        strain=STRAIN.tolist(),
        curve=curve if curve is not None else pull_curve(Tube(1), Pull(), MEDIUM_N),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--full",
        action="store_true",
        help="Run the 12 paths plus one lower pressure reference",
    )
    args = p.parse_args()
    result = full_study() if args.full else representative()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
