"""How strongly does the first pulse depend on the spatial source law?

Fixed tissue energy, no feedback to the benchmark, no liquid heating.
Two rectangular terminals form an illustrative split end of a synthetic tip.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .electric import solve
from .thermal_bound import ColdBath, frozen_geometry, patch, split
from drillbench.studio.thermometry import Tissue

LENGTH = 1.0
WIDTH = 0.3
RADIUS = 0.88
WATTS = 7.0


def terminals(x, y, support, pitch_mm, axis, spacing_mm):
    """Exact projected areas of two patches on the existing cut faces.

    The positive terminal is on the positive side of the indicated axis.
    Preserve the hole in the sheet. Each column has at most one exposed face.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = pitch_mm
    near = spacing_mm / 2.0
    far = near + WIDTH
    if (
        axis not in ("x", "y")
        or support.dtype != np.bool_
        or support.ndim != 3
        or support.shape[:2] != (len(x), len(y))
        or x.ndim != 1
        or y.ndim != 1
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or np.any(support.sum(axis=-1) > 1)
        or not 0 < h <= spacing_mm
        or not math.hypot(far, LENGTH / 2) <= RADIUS
    ):
        raise ValueError("Unresolved or invalid pole geometry")

    def fraction(coord, lo, hi):
        extent = np.minimum(coord + h / 2.0, hi) - np.maximum(coord - h / 2.0, lo)
        return np.clip(extent / h, 0.0, 1.0)

    def terminal(sign):
        u, v = (x, y) if axis == "x" else (y, x)
        surface = np.outer(
            fraction(sign * u, near, far), fraction(v, -LENGTH / 2, LENGTH / 2)
        )
        return support * (surface if axis == "x" else surface.T)[:, :, None]

    return terminal(1), terminal(-1)


def format_power(solution, watts):
    if not (math.isfinite(watts) and watts >= 0):
        raise ValueError("Invalid tissue power")
    return solution.heat_w * (watts / solution.heat_w.sum())


def config():
    """One change at a time from the homogeneous, 4/3 mm anatomy."""
    for gap in (2 / 3, 4 / 3, 2.0):
        for axis in ("x", "y"):
            for spacing in (0.4, 0.8):
                for relative in (1.0, 0.25, 4.0) if gap == 4 / 3 else (1.0,):
                    yield gap, axis, spacing, relative


def compute(access):
    from drillbench.studio.thermal_fixture import Fixture
    from drillbench.studio.window import PROBE, tool_mask
    from drillbench.studio.thermometry import Electrode
    from drillbench.studio.thermal_marks import RimGauge
    from drillbench.studio.probe_path import TARGETS
    from drillbench.studio.pressure_flow import carrier_interval

    h = access.box.pitch
    dt = carrier_interval(access.box)
    steps = round(1.0 / dt)
    if PROBE != RADIUS or abs(steps * dt - 1) > 1.0e-10 or h not in (1 / 3, 1 / 6):
        raise ValueError("Electrode or clock changed")
    tip = TARGETS["first"]
    a, b, _ = tip.tip_mm
    x, y, _ = access.box.xyz
    sheet, sites = frozen_geometry(access)
    gaps = sorted({row[0] for row in config()})
    mask = ~tool_mask(access.box, tip)
    for gap in gaps:
        g = Fixture.make(access.box, access.stock, sheet, sites, gap)
        gauge = RimGauge(g)
        region, index = patch(gauge)
        labels = g.labels[region]
        wet = mask & (g.labels[:, :, g.pad :] == 0)
        original = g.load(tip, Electrode(radius_mm=PROBE), wet)
        support = original.cover > 0
        # The sheet is flat over the first station. Project each rectangle
        # only to the corresponding solid surface, never onto a buried voxel.
        i, j, k = np.nonzero(support)
        if not len(k) or np.any(g.labels[i, j, k + 1] != 0):
            raise ValueError("Missing or buried electrical interface")
        if labels[index] != Tissue.FAT or Tissue.NERVE not in labels:
            raise ValueError("Unregistered thermal probe")
        baths = [
            (
                covered,
                ColdBath(
                    labels, h, dt, cover=original.cover[region] if covered else None
                ),
            )
            for covered in (True, False)
        ]
        for nerve, axis, spacing, alpha in config():
            if nerve != gap:
                continue
            sig = (g.labels >= int(Tissue.VESSEL)).astype(float)
            sig[g.labels == Tissue.FAT] = alpha
            high, low = terminals(
                x.ravel() - a, y.ravel() - b, support, h, axis, spacing
            )
            result = solve(sig, h, high, low)
            watts = format_power(result, WATTS)
            by_tissue = {
                t.name.lower(): float(watts[g.labels == t].sum()) for t in Tissue
            }
            if not math.isclose(sum(by_tissue.values()), WATTS, abs_tol=1e-9):
                raise RuntimeError("Lost energy outside the tissue ledger")
            src = watts[region]
            cases = []
            for covered, bath in baths:
                cases.append(
                    dict(covered=covered, parts=split(bath, src, steps, index))
                )
            yield dict(
                n=round(1 / h),
                gap_mm=gap,
                grid_gap_mm=g.grid_gap_mm,
                axis=axis,
                spacing_mm=spacing,
                fat_relative=alpha,
                areas_mm2=[float(p.sum() * h * h) for p in (high, low)],
                current_error=result.current_error,
                node_error=result.node_error,
                energy_error=result.energy_error,
                tissue_j=by_tissue,
                exterior_j=max(0.0, WATTS - float(src.sum())),
                sensor_direct_w=float(src[index]),
                position_mm=gauge.position_mm,
                cases=cases,
            )


def main():
    from drillbench.studio.window import prepare
    from drillbench.studio.probe_path import refine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    access = prepare()
    rows = [r for a in (access, refine(access)) for r in compute(a)]
    doc = dict(
        schema="drillbench.pole-study/1",
        width_mm=WIDTH,
        length_mm=LENGTH,
        duration_s=1.0,
        tissue_j=WATTS,
        saline_not_modelled_j=20.0 - WATTS,
        rows=rows,
    )
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
