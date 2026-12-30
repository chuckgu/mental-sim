"""Can the old thermal ceiling be supplied by the resident water?

Passive replay of the two independent cold-bath diagnostics only.
This never launches a benchmark episode or changes the applied power.
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np

from drillbench.studio.rf_media import LATENT_J_MG, Tissue, full_latent
from .thermal_bound import ColdBath, patch, frozen_geometry


def budget(booked, available, face):
    if (
        booked.shape != available.shape
        or booked.shape != face.shape
        or face.dtype != bool
        or not np.isfinite(booked).all()
        or not np.isfinite(available).all()
        or np.any(booked < 0)
        or np.any(available <= 0)
    ):
        raise ValueError("Invalid cell inventories")
    extra = np.maximum(booked - available, 0.0)
    missing = math.fsum(extra)
    return dict(
        booked_j=math.fsum(booked),
        unfunded_j=missing,
        no_face_j=math.fsum(extra[~face]),
        water_required_mg=missing / LATENT_J_MG,
        ratio_max=float((booked / available).max()),
        over_cells=int(np.count_nonzero(extra > 0)),
    )


def measure(labels, h, bath, watts):
    available = full_latent(labels, h)[bath.active]
    booked = np.zeros_like(available)
    state = np.full_like(available, 37.0 - 25.0)
    t = labels[bath.active]
    delta = watts[bath.active] * bath.dt / bath.capacity
    samples = []
    ticks = {round(s / bath.dt): s for s in (0.025, 0.1, 0.25, 1.0)}
    if len(ticks) != 4 or any(abs(k * bath.dt - s) > 1e-12 for k, s in ticks.items()):
        raise ValueError("Incompatible diagnostic clock")
    for i in range(1, max(ticks) + 1):
        hot = bath.operator @ state + delta
        state = np.minimum(hot, 100.0 - 25.0)
        booked += (hot - state) * bath.capacity
        if i in ticks:
            ratios = booked / available
            samples.append(
                dict(
                    time_s=ticks[i],
                    ligament_max=float(ratios[t == Tissue.LIGAMENT].max(initial=0.0)),
                    fat_max=float(ratios[t == Tissue.FAT].max(initial=0.0)),
                    **budget(booked, available, bath.leak > 0),
                )
            )
    return samples


def diagnostic(access):
    from drillbench.studio.thermal_fixture import Fixture
    from drillbench.studio.window import PROBE, tool_mask
    from drillbench.studio.thermometry import Electrode
    from drillbench.studio.thermal_marks import RimGauge
    from drillbench.studio.probe_path import TARGETS
    from drillbench.studio.pressure_flow import carrier_interval
    from .pole_study import terminals, format_power
    from .electric import solve

    h = access.box.pitch
    n = round(1 / h)
    sheet, sites = frozen_geometry(access)
    g = Fixture.make(access.box, access.stock, sheet, sites, 4 / 3)
    tip = TARGETS["first"]
    wet = ~tool_mask(g.box, tip) & (g.labels[:, :, g.pad :] == 0)
    z = g.load(tip, Electrode(radius_mm=PROBE, penetration_mm=0.6), wet)
    region, _ = patch(RimGauge(g))
    a, b, _ = tip.tip_mm
    x, y, _ = g.box.xyz
    here = g.labels[region]
    sources = [("exponential", None, None, z.tissue[region] * 7)]
    sigma = (g.labels >= int(Tissue.VESSEL)).astype(float)
    for axis in ("x", "y"):
        for gap in (0.4, 0.8):
            p, m = terminals(x.ravel() - a, y.ravel() - b, z.cover > 0, h, axis, gap)
            w = format_power(solve(sigma, h, p, m), 7)
            sources.append(("solid-only", axis, gap, w[region]))
    for covered in (True, False):
        bath = ColdBath(
            here,
            h,
            carrier_interval(access.box),
            cover=z.cover[region] if covered else None,
        )
        for name, d, gap, w in sources:
            yield dict(
                n=n,
                covered=covered,
                source=name,
                axis=d,
                spacing_mm=gap,
                samples=measure(here, h, bath, w),
            )


def compare(rows, root):
    previous = {}
    for r in json.loads((root / "thermal-bound.json").read_text())["rows"]:
        if r["gap_mm"] == 4 / 3 and r["depth_mm"] == 0.6 and r["share"] == 0.35:
            previous[(r["n"], r["covered"], None, None)] = r["parts"]["all"][
                "solid_vapor_j"
            ]
    for r in json.loads((root / "poles.json").read_text())["rows"]:
        if r["gap_mm"] == 4 / 3 and r["fat_relative"] == 1:
            for c in r["cases"]:
                previous[(r["n"], c["covered"], r["axis"], r["spacing_mm"])] = c[
                    "parts"
                ]["all"]["solid_vapor_j"]
    errors = []
    for r in rows:
        k = (r["n"], r["covered"], r["axis"], r["spacing_mm"])
        reference = previous.pop(k)
        errors.append(abs(reference - r["samples"][-1]["booked_j"]))
    if previous or len(errors) != 20 or not max(errors) < 1e-8:
        raise ValueError("Missing or changed cold-bath calculation")
    return max(errors)


if __name__ == "__main__":
    from drillbench.studio.window import prepare
    from drillbench.studio.probe_path import refine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    init = prepare()
    rows = [r for a in (init, refine(init)) for r in diagnostic(a)]
    error = compare(rows, Path(__file__).resolve().parents[2] / "benchmarks")
    doc = dict(schema="drillbench.vapor-audit/1", legacy_error_j=error, rows=rows)
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
