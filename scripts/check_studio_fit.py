"""Geometric preflight only. Do not cut an artificial window or advance v13 physics."""

import csv

import numpy as np
from scipy.ndimage import map_coordinates

from drillbench.layers import TAGS
from drillbench.layers.patch import Patch
from drillbench.layers.world import HOME
from drillbench.navigation import CASES
from drillbench.spine.anatomy import HI, LO, STEP
from drillbench.studio.bench import OUTPUT
from drillbench.studio.core import Runtime


def occupied(state, points):
    """Sample remaining L4 at RSP points, respecting both sides of the live grid."""
    inner = np.all((points >= LO) & (points <= HI), axis=1)
    field = map_coordinates(state.bone.src, (points + state.bone.center).T, order=1)
    field[inner] = map_coordinates(
        state.stock.field, ((points[inner] - LO) / STEP).T, order=1, mode="nearest"
    )
    return field >= 0.5


def main():
    rows = []
    e = Runtime()
    for case in CASES:
        p = e.open(case, "exchange", 0)
        patch = Patch(case)
        points = patch.rest + patch.center
        previous = None
        for tick in (0, 30, 105):
            state = e.seek(p, 0, tick)
            inside = occupied(state, points)
            assert previous is None or not (inside & ~previous).any()
            previous = inside
            rows.append(
                dict(
                    case=case,
                    tick=tick,
                    cut_mm3=state.record()["cut"],
                    center_x=patch.center[0],
                    center_y=patch.center[1],
                    center_z=patch.center[2],
                    home_inside=int(occupied(state, (patch.center + HOME)[None])[0]),
                    points=len(inside),
                    inside=int(inside.sum()),
                    **{
                        key: int((inside & (patch.tags == i)).sum())
                        for i, key in enumerate(TAGS)
                    },
                )
            )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / "fit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k in (0, 30, 105):
        group = [r for r in rows if r["tick"] == k]
        print(
            "tick",
            k,
            "overlap cases",
            sum(r["inside"] > 0 for r in group),
            "tool home inside",
            sum(r["home_inside"] for r in group),
            "points",
            sum(r["inside"] for r in group),
            "/",
            sum(r["points"] for r in group),
        )


if __name__ == "__main__":
    main()
