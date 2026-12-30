"""Cross the same 220 ms motion with the prespecified material choices."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from drillbench.studio.dura_fibers import Reinforced, reinforce, tube_axes
from drillbench.studio.flexion import Body
from drillbench.studio.tetra_mesh import Elastic
from .fiber_plan import design
from .flex_study import run


def issues(r):
    checks = {
        "incomplete": r["case"]["us"] * r["steps"] == 220000,
        "equilibrium": r["max_residual_n"] < 1.0e-8,
        "orientation": r["min_j"] > 0.0,
        "work": r["sum_abs_residual_n_mm"] <= abs(r["external_n_mm"]) * 1.0e-6,
        "ledger": abs(
            math.fsum(
                [
                    r["external_n_mm"],
                    -r["viscous_n_mm"],
                    -r["backward_n_mm"],
                    -r["stored_n_mm"],
                ]
            )
        )
        <= r["sum_abs_residual_n_mm"] + 1.0e-12,
    }
    return [k for k, v in checks.items() if not v]


def evaluate(c):
    body = Body(
        c.tissue, 6.0, material=Elastic(c.kpa), subdivisions=c.n, penalty=c.penalty
    )
    axes = None
    if c.slack is not None:
        reinforce(body, c.slack)
        axes = body.solid
    elif c.tissue == "dura":
        s = body.solid
        axes = Reinforced(s, tube_axes(s.points, s.cells), 0.0)
    stretch = np.ones(2)
    last = 0

    def inspect(tick, b):
        nonlocal last
        if axes is not None:
            np.maximum(stretch, axes.stretches(b.x).max(axis=0), out=stretch)
        last = tick

    try:
        r, f, x = run(c, body=body, inspect=inspect)
    except ArithmeticError as exc:
        return (
            dict(case=asdict(c), issues=[str(exc)], failed_step=last // c.us + 1),
            None,
            None,
        )
    r.update(
        issues=issues(r),
        max_strain=(stretch - 1.0).tolist() if axes is not None else None,
    )
    return r, f, x


def deltas(f, x, reference, base):
    denominator = np.linalg.norm(reference)
    return dict(
        force_change_n=float(np.linalg.norm(f - reference, axis=1).max()),
        surface_change_mm=float(np.linalg.norm(x - base, axis=2).max()),
        relative_l2=float(np.linalg.norm(f - reference) / denominator)
        if denominator
        else None,
    )


def compare(rows):
    plan = list(design())
    if [r["case"] for r, _, _ in rows] != list(map(asdict, plan)):
        raise ValueError("The full ordered comparison is required")
    output = []
    references = {}
    for c, (r, f, x) in zip(plan, rows, strict=True):
        key = (c.tissue, c.tool)
        if c.variant == "nominal" and (
            c.slack is None and c.kpa == 100.0 or c.slack == 0.0
        ):
            references[key, c.slack] = (f, x)
        baseline = None if c.variant == "nominal" else 0.0
        ref, at = references[key, baseline]
        differences = (
            deltas(f, x, ref, at) if f is not None and ref is not None else None
        )
        output.append(dict(r, paired=differences))
    return output


def study(path):
    rows = []
    for i, c in enumerate(design(), 1):
        row = evaluate(c)
        r = row[0]
        rows.append(row)
        print(
            i,
            c.tissue,
            c.tool,
            c.slack,
            c.kpa,
            c.variant,
            r["issues"],
            r.get("peak_force_n"),
            flush=True,
        )
    result = compare(rows)
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    study(p.parse_args().out)
