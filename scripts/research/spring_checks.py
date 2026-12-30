"""Compare the frozen spring calibration, legacy response and VBD on one clock."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.atlas import BASE
from drillbench.studio.spring_mode import calibrated, Sphere
from drillbench.studio.tissue_fixture import NAMES

from .tissue_calibration import fetch, legacy_run


def errors(rest, ref, trace, final):
    p = ref.protocol
    if (
        trace.shape != (len(p.path), 2)
        or final.shape != rest.shape
        or not np.isfinite(trace).all()
    ):
        raise ValueError("Mismatched spring record")
    ramp = slice(1, round(p.ramp_ms / p.dt_ms) + 1)
    late = slice(p.first, None)
    load, travel = trace[late].mean(axis=0)
    target = ref.final_mm[: len(rest)]
    delta = target - rest
    return dict(
        load_n=float(load),
        displacement_mm=float(travel),
        late_force_pct=float(100 * (load / ref.force_n - 1.0)),
        late_motion_mm=float(travel - ref.history[late, 5].mean()),
        relative_field_pct=float(
            100 * np.linalg.norm(final - target) / np.linalg.norm(delta)
        ),
        field_rmse_mm=float(np.sqrt(np.mean(np.sum((final - target) ** 2, axis=1)))),
        ramp_rmse_mn=float(
            1000 * np.sqrt(np.mean((trace[ramp, 0] - ref.history[ramp, 2]) ** 2))
        ),
    )


def projected(c, p):
    mode = c.mode
    centre = mode.centre_index(p.radius_mm)
    state = c.start()
    probe = Sphere(mode, p.radius_mm, p.stiffness_n_m)
    history = []
    error = 0.0
    for d in p.path:

        def command(x):
            return probe.force(x, d)[0]

        x = state.step(p.dt_ms * 0.001, command)
        error = max(error, abs(state.residual_n))
        history.append((probe.force(x, d)[1], -x * mode.phi[centre, 2]))
    return np.array(history), mode.points(x), error


def evaluate(c, ref):
    p = ref.protocol
    tissue = c.mode.tissue
    t0 = perf_counter()
    trace, q = legacy_run(tissue, p)
    t1 = perf_counter()
    trace[:, 0] *= c.legacy_n_per_unit
    baseline = errors(tissue.rest, ref, trace, q)
    t2 = perf_counter()
    motion, final, residual = projected(c, p)
    t3 = perf_counter()
    result = errors(tissue.rest, ref, motion, final)
    result["balance_n"] = residual
    return dict(
        reference=ref.report,
        legacy=baseline,
        projected=result,
        step_ms=dict(
            reference=1000 * ref.report["wall_s"]["mean"],
            legacy=1000 * (t1 - t0) / len(trace),
            projected=1000 * (t3 - t2) / len(motion),
        ),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = BASE / "benchmarks/spring-mode.json"
    cfg = json.loads(weights.read_text())
    runs = []
    for name in NAMES:
        c = calibrated(name, source=weights)
        for group in ("fit", "step", "check"):
            refs, _, digest = fetch(args.directory, args.mesh, c.mode.tissue, group)
            training = cfg["models"][name]
            if training["mesh"] != digest:
                raise ValueError("Fixture mismatch")
            for arm, ref in refs.items():
                if (
                    group == "fit"
                    and ref.report["digest"] != training["fit"][arm]["digest"]
                ):
                    raise ValueError(
                        "Calibration comparisons require the same training set"
                    )
                row = evaluate(c, ref)
                if row["projected"]["balance_n"] >= 1e-9:
                    raise ValueError("Unbalanced step")
                runs.append(dict(name=name, arm=arm, group=group, **row))
                print(
                    name,
                    arm,
                    "ref_balanced",
                    ref.report["diagnostic"]["balanced"],
                    "force_pct",
                    round(row["projected"]["late_force_pct"], 2),
                    flush=True,
                )
    args.out.write_text(
        json.dumps(
            dict(
                schema="drillbench.spring-checks/1",
                weights=hashlib.sha256(weights.read_bytes()).hexdigest(),
                runs=runs,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
