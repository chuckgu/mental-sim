"""Reproduce edge, entrapment and thermal comparisons on CPU.

The clamp acts on a copy of the inflated tube. Every measurement is outside
the public tasks. The two mesh endpoints are crossed, not averaged.
"""

import argparse
import json
import math
from pathlib import Path

from drillbench.studio.dura_contact import Indent, measure, STIFFNESS
from drillbench.studio.dura_edge import (
    RADIUS,
    WALL,
    EDGES,
    RPM,
    MU,
    GC,
    exposure,
    bounds,
)
from drillbench.studio.dura_rim import (
    Supported,
    first_limit,
    force_sweep,
    pinch_cases,
    RIM_RULE,
    RIM_STIFFNESS,
    limit_ratio,
)
from drillbench.studio.dura_rub import (
    AIR,
    WATER,
    FILMS,
    K,
    ALPHA,
    T0,
    ENV,
    MARK,
    heating,
    threshold_flux,
)

DEPTHS = (0.2, 0.5, 1.0, 1.1, 2.0, 3.0)
# Display samples on the steep part of the force curve, including the last
# common intact depth. These are descriptive, not advance predictions.
BONDED = (0.5, 0.7, 0.8, 0.9, 0.94, 0.95)
CONTROL = (0.5, 1.0, 2.0, 3.0)


def unrestrained(refinement, head_cm, *, stiff=False):
    body = Supported(refinement, bonded=False) if stiff else Indent(refinement, head_cm)
    rows = []
    for d, x in body.path():
        if d not in (CONTROL if stiff else DEPTHS):
            continue
        row = measure(body, x, d)
        rows.append(exposure(body, x, row, unsupported=not stiff))
    return rows


def restrained(refinement):
    body = Supported(refinement)
    rows = []
    samples = []
    previous = None
    for row, x in body.contact_path():
        rows.append(row)
        if row["depth_mm"] in BONDED:
            samples.append(exposure(body, x, row, unsupported=False))
        if limit_ratio(row) >= 1 or row["reaction_n"][2] >= 5:
            if previous is not None and previous[0]["depth_mm"] not in BONDED:
                samples.append(
                    exposure(body, previous[1], previous[0], unsupported=False)
                )
            samples.append(exposure(body, x, row, unsupported=False))
        previous = row, x
    return rows, samples


def paired(left, right, depths):
    pairs = []
    for d in depths:
        a, b = (next(x for x in trial if x["depth_mm"] == d) for trial in (left, right))
        mix = bounds(a, b)
        mix["rub"] = heating(mix)
        pairs.append(mix)
    return pairs


def series(coarse, fine, depths):
    return dict(samples=[coarse, fine], ranges=paired(coarse, fine, depths))


def assemble(free, clamped, controls):
    runs = []
    for (trace, samples), n in zip(clamped, (1, 2), strict=True):
        first = first_limit(trace)
        if first and first["depth_bracket_mm"][0] < max(BONDED):
            raise ValueError("A selected displacement follows the first limit")
        runs.append(dict(refinement=n, trace=trace, samples=samples, first=first))
    pinned = paired(runs[0]["samples"], runs[1]["samples"], BONDED)
    at_end = pinned[-1]
    frozen = {}
    for name in ("total_mm", "one_mm"):
        frozen[name] = force_sweep(at_end["high"][name], at_end["low"][name])
    clamp_thickness = sorted(
        next(
            r["normal_wall_mm"] for r in run["samples"] if r["depth_mm"] == max(BONDED)
        )
        for run in runs
    )
    return dict(
        format="dura-edge/1",
        base="dura-contact/1",
        rpm=RPM,
        axis_order=["axial", "hoop"],
        radius_mm=RADIUS,
        nominal_wall_mm=WALL,
        edges=EDGES,
        toughness_kj_m2=GC,
        mu=MU,
        stiffness_n_mm3=STIFFNESS,
        heat=dict(
            initial_c=T0,
            fluid_c=ENV,
            marker_c=MARK,
            conductivity_w_m_k=K,
            diffusivity_m2_s=ALPHA,
            air=AIR,
            water=WATER,
            films=FILMS,
            required_w_m2=[
                dict(time_s=dt, h=h, flux=threshold_flux(dt, h))
                for dt in (0.1, 0.3, 1.0)
                for h in FILMS
            ],
        ),
        free=[dict(head_cm=h, **series(*free[h], DEPTHS)) for h in (15.3, 3.0)],
        rim=dict(
            opening_radius_mm=RADIUS,
            stiffness_n_mm3=RIM_STIFFNESS,
            subdivisions=RIM_RULE,
            attached=runs,
            ranges=pinned,
            unloaded_control=series(*controls, CONTROL),
            frozen_depth_mm=max(BONDED),
            frozen=frozen,
        ),
        pinch=dict(
            loaded_wall_mm=clamp_thickness,
            axial_window_mm=math.sqrt((RADIUS + WALL) ** 2 - RADIUS**2),
            cases=pinch_cases(clamp_thickness),
        ),
    )


def study():
    free = {h: [unrestrained(n, h) for n in (1, 2)] for h in (15.3, 3.0)}
    clamped = [restrained(n) for n in (1, 2)]
    controls = [unrestrained(n, 15.3, stiff=True) for n in (1, 2)]
    return assemble(free, clamped, controls)


def write_report(data, output):
    output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_report(study(), parser.parse_args().output)
