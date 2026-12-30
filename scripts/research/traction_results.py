"""Compare static equilibrium, Newton VBD and the frozen spring projection."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from drillbench.studio.spring_mode import calibrated
from .indentation import Elastic
from .traction import read, slab, loads
from .static_traction import Solid


def check_record(r, h, load, area, dt, guess):
    duration = r["duration_ms"]
    n = round(duration / dt)
    if (
        r["dt_ms"] != dt
        or r["predictor"] != guess
        or not np.isclose(r["applied_mn"], load)
        or not np.isclose(r["area_mm2"], area)
        or not np.isclose(r["pressure_kpa"], load / area)
        or h.shape != (n + 1, 5)
        or not np.isfinite(h).all()
        or not np.allclose(
            h[:, 0],
            load * np.minimum(1.0, np.arange(n + 1) * dt / 100.0),
            atol=1.0e-10,
            rtol=0.0,
        )
    ):
        raise ValueError("Mismatched motion or footprint")
    window = round((100.0 if duration == 300.0 else 200.0) / dt)
    tail = h[-window:]
    for k, key in enumerate(
        ("mean_support_mn", "mean_lift_mm", "mean_rim_mm"), start=1
    ):
        if not np.isclose(r[key], tail[:, k].mean(), rtol=1.0e-11, atol=1.0e-12):
            raise ValueError("Readout differs from the trace")
    sd = tail[:, 1].std()
    passed = bool(abs(r["mean_support_mn"] / load - 1) <= 0.05 and sd / load <= 0.1)
    if (
        not np.isclose(sd, r["sd_support_mn"], atol=1.0e-12, rtol=1.0e-11)
        or r["balanced"] != passed
    ):
        raise ValueError("Readout omitted an equilibrium failure")


def matched_window(h, dt):
    """Same interval for both tissue predictors, even when one runs longer."""
    n = round(500 / dt)
    if h.shape[0] <= n:
        raise ValueError("Missing 500 ms sample")
    interval = h[round(300 / dt) + 1 : n + 1]
    return dict(
        support_mn=float(interval[:, 1].mean()),
        support_sd_mn=float(interval[:, 1].std()),
        lift_mm=float(interval[:, 2].mean()),
    )


def reference(path, name, index, load, area, dt, guess="velocity"):
    key = f"{guess}-{name}-{dt}-{index}"
    row = json.loads((path / (key + ".json")).read_text())
    with np.load(path / (key + ".npz"), allow_pickle=False) as data:
        expected = (
            300.0 if name.startswith("slab") else (500.0 if guess == "free" else 1100.0)
        )
        if row["duration_ms"] != expected:
            raise ValueError("Wrong end time")
        h = data["history"]
        check_record(row, h, load, area, dt, guess)
        if expected >= 500:
            row["at_500ms"] = matched_window(h, dt)
    return row


def static_row(mesh, foot, load):
    f = np.zeros_like(mesh.points_mm)
    f[:, 2] = foot.weights * (load * 0.001)
    x, marks = Solid(mesh, Elastic()).balance(f)
    marks.update(
        lift_mm=float(foot.weights @ (x[:, 2] - mesh.points_mm[:, 2])),
        rim_mm=foot.rise(x),
    )
    if abs(marks["support_mn"] + load) > 1.0e-5 or marks["residual_n"] > 1e-10:
        raise ValueError("Failed independent equilibrium")
    return marks, x


def projected_row(mesh, foot, load, cal, exact):
    n = len(cal.mode.phi)
    if not np.array_equal(cal.mode.tissue.rest, mesh.points_mm[:n]):
        raise ValueError("Not the fitted geometry")
    arm = -float(foot.weights[:n] @ cal.mode.phi[:, 2])

    def residual(x):
        return cal.n_per_unit * cal.mode.generalized(x) + load * 0.001 * arm

    x = brentq(residual, -1.0, 0.0, xtol=1.0e-13)
    q = mesh.points_mm.copy()
    q[:n] = cal.mode.points(x)
    return dict(
        x_mm=x,
        lift_mm=-x * arm,
        rim_mm=foot.rise(q),
        relative_field_pct=float(
            100
            * np.linalg.norm(q[:n] - exact[:n])
            / np.linalg.norm(exact[:n] - mesh.points_mm[:n])
        ),
        residual_n=abs(residual(x)),
    )


def study(path):
    rows = []
    for name in ("slab3", "slab5", "slab7", *loads()):
        is_block = name.startswith("slab")
        if is_block:
            mesh, foot = slab(int(name[-1]))
            levels = (foot.area_mm2,)
        else:
            mesh, foot = read(path, name)
            cal = calibrated(name)
            levels = loads()[name]
        for i, force in enumerate(levels):
            v = reference(path, name, i, force, foot.area_mm2, 2)
            marks, x = static_row(mesh, foot, force)
            row = dict(name=name, applied_mn=force, static=marks, vbd=v)
            if is_block:
                k = np.argmin(np.linalg.norm(mesh.points_mm, axis=1))
                marks["centre_mm"] = float(x[k, 2] - mesh.points_mm[k, 2])
            else:
                row["projected"] = projected_row(mesh, foot, force, cal, x)
                row["half_dt"] = reference(path, name, i, force, foot.area_mm2, 1)
            if name in ("slab3", "nerve"):
                row["unmodified"] = reference(
                    path, name, i, force, foot.area_mm2, 2, "free"
                )
            print(name, force, marks["lift_mm"], v["mean_lift_mm"], flush=True)
            rows.append(row)
    return dict(schema="drillbench.traction/1", cases=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(study(args.directory), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
