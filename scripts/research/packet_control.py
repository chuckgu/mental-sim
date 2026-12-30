"""Transport sensitivity to pre-discharge quadrature at fixed cut and controls."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
import json
import math

from drillbench.studio.lavage import DEFAULT_ACCESS, evaluate, controller
from drillbench.studio.wet import Experiment, irrigate
from .optical_sampling import selection


def compare(a, b):
    if not (len(a) == len(b) >= 8) or not all(math.isfinite(v) for v in a + b):
        raise ValueError("Expected at least eight finite paired outcomes")
    paired = [y - x for x, y in zip(a, b, strict=True)]
    limit = 2.0 * max(stdev(a), stdev(b))
    return dict(
        before=[mean(a), stdev(a)],
        after=[mean(b), stdev(b)],
        difference=[mean(paired), stdev(paired)],
        two_sd=limit,
        within=abs(mean(paired)) <= limit,
    )


def one(tape, cap, k):
    opts = replace(DEFAULT_ACCESS, offset_s=k / 1000, max_extinction_mm2=cap)
    trial = evaluate(tape, controller("inside"), resolution=opts)
    s = trial.summary
    if s["tool_collision"] or s["contacts"]:
        raise ValueError("Fixed control trace changed")
    m = s["mineral_mm3"]
    return dict(
        phase_ms=k,
        max_extinction_mm2=cap,
        engine=s["engine"],
        task=s["task"],
        optics=s["optics"],
        roof_mm3=s["roof_mm3"],
        packets=s["packets"],
        mineral_mm3=m["released"],
        marrow_mm3=s["marrow_mm3"]["released"],
        floor_mm3=s["mineral_on_floor_mm3"],
        aspirated=m["aspirated"] / m["released"],
        full_T=s["mean_transmission"],
        half_T=s["half_mean_transmission"],
        half_seed=s["half_seed"],
        full_visible=s["end_floor_visible"],
        half_visible=s["half_end_floor_visible"],
        material_error=s["max_material_relative"],
        water_error=s["max_flow_relative"],
        wall_s=s["wall_s"],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("timing", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists")
    timing = json.loads(args.timing.read_text())
    # The original timing rule describes the archived pilot only. Shared
    # GPU costs must not change the transport resolution of this control.
    if selection(timing["runs"])["selected_mm2"] != timing["selected_mm2"]:
        raise ValueError("Inconsistent timing record")
    cap = DEFAULT_ACCESS.max_extinction_mm2
    if cap not in {r["max_extinction_mm2"] for r in timing["runs"]}:
        raise ValueError("Unknown quadrature profile")
    tape = irrigate(Experiment(width=0.0), capture=False)
    rows = []
    for k in range(10):
        for level in (0.0, cap) if k % 2 == 0 else (cap, 0.0):
            row = one(tape, level, k)
            rows.append(row)
            print(
                k,
                level,
                row["floor_mm3"],
                row["aspirated"],
                round(row["wall_s"], 2),
                flush=True,
            )
    for key in ("mineral_mm3", "marrow_mm3"):
        v = [r[key] for r in rows]
        if max(v) - min(v) > 1e-8:
            raise ValueError("Release volume changed")
    stats = {}
    for key in ("floor_mm3", "aspirated"):
        stats[key] = compare(
            *([r[key] for r in rows if r["max_extinction_mm2"] == b] for b in (0, cap))
        )
    out = dict(
        path="narrow",
        policy="inside",
        pitch_mm=1 / 3,
        selected_mm2=cap,
        stats=stats,
        trials=rows,
    )
    with args.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
