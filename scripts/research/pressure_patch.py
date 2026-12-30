"""Preserve all 182 differential pressure trials and unmatched finite grid changes."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from drillbench.studio.dura_fibers import Reinforced, reinforce, tube_axes
from drillbench.studio.flex_window import Window, Deep
from drillbench.studio.tetra_mesh import Elastic
from drillbench.studio.patch_pressure import Patch, ProjectionError
from drillbench.studio.pressure_equilibrium import solve
from .pressure_patch_plan import design, STAGES


class Instrumented(Patch):
    """Count rejected candidates without changing their acceptance."""

    def integrate(self, *args, **kwargs):
        try:
            return super().integrate(*args, **kwargs)
        except ProjectionError as exc:
            self.rejected[str(exc)] += 1
            raise


def sampler(window, patch):
    """Integer liquid count relative to rest, on the two original Cartesian grids."""
    samples = []
    for n in (3, 6):
        box = Deep(1.0 / n)
        x, y, _ = box.xyz
        rays = (
            (x >= patch.left[0])
            & (x < patch.right[0])
            & (y >= patch.left[1])
            & (y < patch.right[1])
        )
        if rays.sum() != round(n * n * patch.area):
            raise RuntimeError("Inconsistent covered columns")
        mask = window.masks(box, window.body.rest)[0]
        samples.append((box, mask.astype(np.int8), rays))

    def count(points):
        result = []
        for box, initial, rays in samples:
            occupied = window.masks(box, points)[0]
            result.append(int(np.sum((initial - occupied)[:, :, 1:-1] * rays)))
        return result

    return count


def series(c, *, on_success=None):
    w = Window(6.0, c.tissue, material=Elastic(c.kpa))
    body = w.body
    if c.slack is not None:
        reinforce(body, c.slack)
    a = body.solid
    axes = None
    if c.tissue == "dura":
        axes = (
            a
            if c.slack is not None
            else Reinforced(a, tube_axes(a.points, a.cells), 0.0)
        )
    field = Instrumented(body.skin.faces, c.centre)
    field.rejected = Counter()
    grid = sampler(w, field)
    zero = solve(body, field, 0.0)
    if not (
        np.array_equal(zero.x, body.rest) and zero.positive and zero.residual_n < 1.0e-8
    ):
        raise RuntimeError("Invalid unloaded state")
    rows = []
    for stages in STAGES:
        start = zero
        for pressure in stages:
            field.rejected = Counter()
            row = dict(pressure_mmhg=pressure, rejected=field.rejected)
            rows.append(row)
            try:
                state = solve(body, field, pressure, initial=start.x)
            except (ArithmeticError, ValueError) as exc:
                row["issue"] = str(exc)
                continue

            low, high = field.heights(state.x)
            bottom = float(Deep().lower[2])
            row.update(
                min_height_mm=low,
                max_height_mm=high,
                inside_box=bool(bottom <= low and high <= -bottom),
            )
            issue = None
            if state.residual_n >= 1.0e-8 or state.min_j <= 0.0:
                issue = "Unresolved equilibrium"
            elif not state.positive:
                issue = "Indefinite final tangent"
            disp = state.x - body.rest
            strains = (
                None if axes is None else (axes.stretches(state.x).max(axis=0) - 1.0)
            )
            row.update(
                issue=issue,
                force_n=state.resultant_n,
                energy_n_mm=state.energy_n_mm,
                iterations=state.iterations,
                extra_mm3=state.extra_mm3,
                mean_drop_mm=state.extra_mm3 / field.area,
                max_displacement_mm=float(np.linalg.norm(disp, axis=1).max()),
                max_lateral_mm=float(np.linalg.norm(disp[:, :2], axis=1).max()),
                min_j=state.min_j,
                residual_n=state.residual_n,
                strain=strains.tolist() if strains is not None else None,
                beyond_tested_range=bool(strains.max() > 0.10)
                if strains is not None
                else None,
                extra_cells=grid(state.x),
            )
            if not issue:
                start = state
                if on_success is not None:
                    on_success(w, field, state, pressure)
    return dict(case=asdict(c), rest_n=zero.residual_n, rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = []
    for i, c in enumerate(design()):
        record = series(c)
        data.append(record)
        print(i + 1, c, sum(r["issue"] is not None for r in record["rows"]), flush=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
