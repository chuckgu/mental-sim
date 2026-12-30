"""Matched ramp, lateral travel and release on exposed tissue. No flow."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import numpy as np
from drillbench.studio.contact_field import Skin, Tool, PENALTY
from drillbench.studio.flexion import Body
from drillbench.studio.lamina import RADIUS


@dataclass(frozen=True)
class Case:
    tissue: str
    tool: str
    n: int = 8
    us: int = 2000
    penalty: float = PENALTY


def design():
    for tissue in ("ligament", "dura"):
        for tool in ("ball", "tube"):
            a = Case(tissue, tool)
            yield from (
                a,
                replace(a, n=2 * a.n),
                replace(a, us=a.us // 2),
                replace(a, penalty=a.penalty * 2),
            )


def poses(c):
    for tick in range(c.us, 220001, c.us):
        stroke = min(tick, 80000, 220000 - tick) * 3.0e-6
        z = -6.0 + 0.03 - stroke
        x = 0.45 + min(max(tick - 80000, 0), 60000) * 5.0e-6
        if c.tool == "ball":
            yield tick, Tool.ball((x, 0.4, z + RADIUS))
        else:
            yield tick, Tool.tube((x, 0.4, z))


def run(case, *, body=None, inspect=None):
    b = (
        body
        if body is not None
        else Body(case.tissue, 6.0, subdivisions=case.n, penalty=case.penalty)
    )
    dense = Skin(b.rest, b.skin.faces, subdivisions=32)
    forces, positions = [], []
    work = damping = loss = residual = balance = overlap = checked = 0.0
    min_j = 1.0
    steps = iterations = 0
    start = time.perf_counter()
    for tick, tool in poses(case):
        trial = b.solve([tool], dt=case.us * 1.0e-6)
        c = trial.loads[0]
        b.accept(trial)
        if inspect is not None:
            inspect(tick, b)
        work += trial.external_n_mm
        damping += trial.viscous_n_mm
        loss += trial.backward_n_mm
        balance += abs(trial.error_n_mm)
        residual = max(residual, trial.residual_n)
        min_j = min(min_j, trial.min_j)
        iterations += trial.iterations
        steps += 1
        overlap = max(overlap, c.overlap_mm)
        if tick % 2000 == 0:
            forces.append(c.force_n)
            positions.append(b.x[b.skin.nodes] - b.rest[b.skin.nodes])
            checked = max(checked, dense.contact(b.x, tool).overlap_mm)
    f = np.array(forces)
    at = np.array(positions)
    r = dict(
        case=asdict(case),
        steps=steps,
        iterations=iterations,
        omega_rad_s=b.omega_rad_s,
        peak_force_n=float(np.linalg.norm(f, axis=1).max()),
        peak_side_n=float(np.linalg.norm(f[:, :2], axis=1).max()),
        peak_mm=b.peak_mm,
        final_mm=float(np.linalg.norm(at[-1], axis=1).max()),
        max_residual_n=residual,
        min_j=min_j,
        overlap_mm=overlap,
        checked_overlap_mm=checked,
        external_n_mm=work,
        viscous_n_mm=damping,
        backward_n_mm=loss,
        stored_n_mm=b.total_n_mm,
        sum_abs_residual_n_mm=balance,
        wall_s=time.perf_counter() - start,
    )
    return r, f, at


def audit(rows):
    if [r["case"] for r in rows] != list(map(asdict, design())):
        raise ValueError("Use the full ordered plan")
    for r in rows:
        if not (
            r["steps"] * r["case"]["us"] == 220000
            and r["min_j"] > 0.0
            and r["max_residual_n"] < 1.0e-8
            and r["peak_force_n"] > 0.0
            and r["viscous_n_mm"] > 0.0
            and r["sum_abs_residual_n_mm"] <= 1.0e-6 * abs(r["external_n_mm"])
            and abs(
                r["external_n_mm"]
                - r["stored_n_mm"]
                - r["viscous_n_mm"]
                - r["backward_n_mm"]
            )
            <= r["sum_abs_residual_n_mm"] + 1e-12
        ):
            raise ValueError("Unbalanced contact trajectory")


def study(path):
    rows = []
    for i, c in enumerate(design()):
        r, f, x = run(c)
        if i % 4 == 0:
            f0, x0 = f, x
        r["peak_delta_n"] = float(np.linalg.norm(f - f0, axis=1).max())
        r["max_delta_mm"] = float(np.linalg.norm(x - x0, axis=2).max())
        r["relative_l2"] = float(np.linalg.norm(f - f0) / np.linalg.norm(f))
        rows.append(r)
        print(
            i + 1,
            c.tissue,
            c.tool,
            "force",
            round(1000 * r["peak_force_n"], 4),
            "peak gap",
            round(r["checked_overlap_mm"], 6),
            "l2",
            round(r["relative_l2"], 5),
            "wall_s",
            round(r["wall_s"], 2),
            flush=True,
        )
        path.with_suffix(".partial").write_text(
            json.dumps(rows, allow_nan=False) + "\n"
        )
    audit(rows)
    path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    study(p.parse_args().out)
