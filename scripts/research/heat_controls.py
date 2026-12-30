"""Matched nominal probe-heating controls for the synthetic circuit only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from drillbench.navigation import CASES
from drillbench.studio.core import Runtime
from drillbench.studio.rig import ENGINE, Rig


def pair(arg):
    code, lag = arg
    engine = Runtime()
    a = engine.open(code, "rig_heat", lag, rig=Rig())
    p, idx = engine.control(a)
    heated, cold = engine.trace(p, 0), engine.trace(p, idx)
    mechanics = [
        "tool",
        "x",
        "y",
        "z",
        "force",
        "cut",
        "spill",
        "coverage",
        "ligament_load",
        "protected_n",
        "openings",
    ]
    mechanics.extend(f"{field}{i}" for i in range(1, 7) for field in ("q", "tau"))
    first = next(row["step"] for row in heated if row["request"] == "heat")
    for u, v in zip(heated, cold, strict=True):
        if v["request"] != ("hold" if u["request"] == "heat" else u["request"]):
            raise ValueError("Unmatched control")
        if any(u[k] != v[k] for k in mechanics) or (u["step"] < first and u != v):
            raise ValueError("Mechanical mismatch")

    def summary(rows):
        end = rows[-1]
        return dict(
            heat_s=end["heating_s"],
            peak_au=end["peak_heat"],
            nerve_peak_au=end["nerve_heat"],
            final_rate_au_s=end["leak"],
            total_issued_au=end["issued"],
            max_mass_residual_au=max(
                abs(r["issued"] - r["active"] - r["drained"]) for r in rows
            ),
            max_pressure_residual=end["balance"],
        )

    return dict(
        case=code,
        lag_ms=100 * lag,
        asset=a["asset"],
        digests=[item["digest"] for item in p["paths"]],
        replaced_requests=p["paths"][idx]["count"],
        first_request=first,
        matched_samples=len(heated),
        opened_nodes=heated[-1]["openings"],
        heated=summary(heated),
        control=summary(cold),
    )


def report(workers):
    with ProcessPoolExecutor(workers) as pool:
        pairs = list(pool.map(pair, [(c, lag) for c in CASES for lag in [0, 1]]))
    return dict(
        engine=ENGINE,
        rig=Rig().data(),
        policy="rig_heat",
        cases=len(CASES),
        note="Synthetic transport model. Rate and heat are arbitrary units. The control changes only heat requests to hold.",
        pairs=pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    print(json.dumps(report(parser.parse_args().workers), indent=2, allow_nan=False))
