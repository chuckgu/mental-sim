"""Compare optical assumptions and matched grid changes in published /3 tables.

Print changes of sign and unresolved contrasts. This does not assign ranks.
"""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from statistics import mean
import json

from .wash_series import PHASES, GRID_CLOCKS, PATHS, recovery

VIEWS = ("end_floor_visible", "mean_transmission", "cut_transmission")
OPTICAL = (*VIEWS, "recovered", "median_s")
METRICS = (*OPTICAL, "aspirated", "floor_mm3")


def select(cell, clocks):
    offsets = cell["offset_us"]
    keyed = dict(zip(offsets, cell["measurements"], strict=True))
    wanted = [1000 * p for p in clocks]
    if len(keyed) != len(offsets) or not keyed.keys() >= set(wanted):
        raise ValueError("Missing or duplicate clock")
    return [keyed[t] for t in wanted]


def measures(rows, q=""):
    """An unknown spot value prevents comparing its mean. A timeout is a non-event."""
    times = recovery([None if r["failure"] else r["recovery_s" + q] for r in rows])
    values = dict(
        recovered=times["recovered"] / times["attempts"], median_s=times["median_s"]
    )
    for key in (*VIEWS, "aspirated", "floor_mm3"):
        series = [r[key + q if key in VIEWS else key] for r in rows]
        values[key] = mean(series) if None not in series else None
    return values


def flipped(x, y, u, v):
    if any(z is None for z in (x, y, u, v)):
        return False
    return (x - y) * (u - v) < 0 and min(abs(x - y), abs(u - v)) > 1.0e-12


def reversals(first, second, *, primary):
    a, b = (
        select(c, PHASES) if primary else c["measurements"] for c in (first, second)
    )
    x, y, u, v = measures(a), measures(b), measures(a, "_q1"), measures(b, "_q1")
    return [k for k in OPTICAL if flipped(x[k], y[k], u[k], v[k])]


def pair_grids(coarse, fine):
    if (
        not coarse["withdraw"]
        or not fine["withdraw"]
        or any(coarse[k] != fine[k] for k in ("path", "choice"))
    ):
        raise ValueError("Mismatched settings")
    return dict(
        coarse=measures(select(coarse, GRID_CLOCKS)),
        fine=measures(select(fine, GRID_CLOCKS)),
    )


def compare(a, b, key):
    x, y = a["coarse"][key], b["coarse"][key]
    u, v = a["fine"][key], b["fine"][key]
    if None in (x, y, u, v):
        return None
    grid = max(abs(x - u), abs(y - v))
    gap = min(abs(x - y), abs(u - v))
    return dict(inverted=flipped(x, y, u, v), grid_exceeds_gap=grid > gap + 1.0e-12)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("controls", type=Path)
    p.add_argument("--grid", type=Path)
    p.add_argument(
        "--replication",
        type=Path,
        help="Fresh, exact coarse reruns made by the grid solver",
    )
    opts = p.parse_args()
    data = json.loads(opts.controls.read_text())
    fine = json.loads(opts.grid.read_text()) if opts.grid else None
    paired_data = data
    if opts.replication:
        from .wash_replication import verify

        if not fine:
            p.error("Replication requires the grid file")
        paired_data = json.loads(opts.replication.read_text())
        verify(data, paired_data, fine["profile"])
    if data["group"] != "controls" or (
        fine and (fine["group"] != "grid" or paired_data["profile"] != fine["profile"])
    ):
        p.error("Use controls and grid tables from the same engine")
    for path in PATHS:
        for withdraw in (True, False):
            cells = {
                c["choice"]: c
                for c in data["cells"]
                if c["path"] == path and c["withdraw"] == withdraw
            }
            for primary in (True, False):
                for a, b in combinations(cells, 2):
                    changed = reversals(cells[a], cells[b], primary=primary)
                    if changed:
                        print(
                            "Q2/Q1",
                            path,
                            "lift" if withdraw else "hold",
                            "primary" if primary else "all",
                            a,
                            b,
                            *changed,
                        )
            if not fine or not withdraw:
                continue
            fine_cells = {c["choice"]: c for c in fine["cells"] if c["path"] == path}
            for a, b in combinations(fine_cells, 2):
                changed = reversals(fine_cells[a], fine_cells[b], primary=False)
                if changed:
                    print("Q2/Q1", path, "lift", "grid", a, b, *changed)
            matches = {
                c["choice"]: c
                for c in paired_data["cells"]
                if c["path"] == path and c["withdraw"]
            }
            paired = {
                name: pair_grids(matches[name], c) for name, c in fine_cells.items()
            }
            if cells.keys() != paired.keys():
                p.error("Missing grid pairs")
            for k in METRICS:
                values = [compare(a, b, k) for a, b in combinations(paired.values(), 2)]
                known = [x for x in values if x is not None]
                print(
                    path,
                    k,
                    "comparable",
                    len(known),
                    "of",
                    len(values),
                    "inverted",
                    sum(x["inverted"] for x in known),
                    "grid>gap",
                    sum(x["grid_exceeds_gap"] for x in known),
                )


if __name__ == "__main__":
    main()
