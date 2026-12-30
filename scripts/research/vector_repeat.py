"""Repeat all nonlinear paths with an additional station between observations."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .vector_study import Fixture, audit, plan
from .vector_reference import Constraint


def compare(blocks):
    audit(blocks)
    dense = tuple(
        x
        for a, b in zip((0.0, *plan.DEPTHS[:-1]), plan.DEPTHS, strict=True)
        for x in ((a + b) / 2, b)
    )
    # Use increments of at most 1/8 mm also on the last millimetre.
    grid = sorted(set(dense) | {k / 8 for k in range(1, 17)})
    fixture = None
    count = 0
    errors = []
    for p, block in zip(plan.paths(), blocks, strict=True):
        if fixture is None or fixture.name != p.tissue:
            fixture = Fixture(p.tissue)
        grip = fixture.grip(p.site_mm)
        c = Constraint(fixture.solid, grip.weights)
        rows = {r["mm"]: r for r in block["rows"]}
        for d, q in zip(grid, c.trace(p.unit, grid), strict=True):
            if d not in rows:
                continue
            r = rows[d]
            if "failure" in r:
                raise ValueError("A nominal comparison failed")
            errors.append(
                (
                    np.linalg.norm(q.force_n - r["ref_n"]),
                    abs(q.energy_n_mm - r["energy_reference_n_mm"]),
                    abs(q.min_j - r["min_j"]),
                )
            )
            count += 1
    return dict(
        stations=count,
        maximum=dict(
            zip(
                ("force_n", "energy_n_mm", "min_j"),
                map(float, np.max(errors, axis=0)),
                strict=True,
            )
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(json.loads(args.results.read_text())["cases"]), allow_nan=False
        )
    )
