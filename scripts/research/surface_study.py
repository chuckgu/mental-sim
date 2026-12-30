"""Replay the two declared lip samplings under identical force and pressure."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from drillbench.studio.hydraulics import Tube
from drillbench.studio.surface_modes import TissueSurface
from .aspiration_study import design


def predict(record, model):
    case = record["case"]
    pressure = record["pressure_mmhg"]
    vacuum = case["vacuum_mmhg"]
    offset = record["modal"]["plane_mm"] - model.top
    if (
        model.spring.mode.tissue.name != case["name"]
        or not np.isfinite(pressure)
        or pressure < 0
    ):
        raise ValueError("Invalid tissue or pressure")
    f = np.zeros_like(model.axis)
    for node, value in record["nodal_mn"]:
        j = int(np.searchsorted(model.nodes, node))
        if j >= len(f) or model.nodes[j] != node or f[j] or not value > 0:
            raise ValueError("Unresolved or duplicated surface force")
        f[j] = value * 0.001
    if not abs(f.sum() * 1000 - record["applied_mn"]) < 1e-10:
        raise ValueError("Different resultant force")
    r = model.equilibrium(f, offset)
    s, _ = model.loading(r.y, offset)
    rate = 0.0 if vacuum is None else Tube().flow(pressure - vacuum, s)
    return dict(
        contact=r.normal_mn > 1.0e-8,
        gap_mm=r.gap_mm,
        rim_mn=r.normal_mn,
        residual_n=r.residual_n,
        complement_n_mm=r.complement_n_mm,
        opening=s,
        rate_ml_min=rate,
        load_rise_mm=float(f @ r.y / f.sum()) if f.any() else 0.0,
        central_mm=float(model.dual @ r.y),
    )


def compare(rows):
    cases = [p for p in design() if p.dt_us == 250 and p.quadrature == 1]
    if [row["case"] for row in rows] != list(map(asdict, cases)):
        raise ValueError("Pass each matched force exactly once in plan order")
    models = {}
    result = []
    for case, row in zip(cases, rows, strict=True):
        if case.name not in models:
            models[case.name] = [TissueSurface(case.name, quadrature=i) for i in (1, 2)]
        coarse, fine = models[case.name]
        result.append(
            dict(
                case=asdict(case),
                surface=predict(row, coarse),
                fine_surface=predict(row, fine),
            )
        )
    return result


def differences(rows, result, q=1):
    pre = {1: "", 2: "fine_"}[q]
    for source, row in zip(rows, result, strict=True):
        if row["case"] != source["case"]:
            raise ValueError("Different commands or row order")
        base = source[pre + "deformed"]

        def error(compare):
            return {
                k: abs(compare[k] - base[k])
                for k in ("rim_mn", "opening", "rate_ml_min")
            }

        b = source[pre + "modal"]
        r = row[pre + "surface"]
        yield dict(
            case=row["case"],
            applied=source["applied_mn"] > 0.0,
            missed_contact=r["contact"] != base["contact"],
            original=error(b),
            surface=error(r),
        )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("loads", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    raw = args.loads.read_bytes()
    source = json.loads(raw)
    if source["schema"] != "drillbench.rim/1":
        raise ValueError("Wrong reference format")
    rows = source["cases"]
    result = compare(rows)
    for q in (1, 2):
        checks = list(differences(rows, result, q))
        print(
            f"quadrature {q}, contact disagreements",
            sum(r["missed_contact"] for r in checks),
        )
        for kind in ("original", "surface"):
            active = [r[kind] for r in checks if r["applied"]]
            for measure in active[0]:
                d = [r[measure] for r in active]
                print(kind, measure, len(d), np.mean(d), max(d))
    obj = dict(
        schema="drillbench.surface-check/1",
        source=hashlib.sha256(raw).hexdigest(),
        cases=result,
    )
    args.out.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
