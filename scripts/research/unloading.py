"""Audit the frozen /1 episodes at zero gauge pressure, without re-simulating."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math

from drillbench.studio.wound import Lesion

from . import pressure_hold
from .bleed_study import audit, design, fingerprint


def at_release(lesion, trace):
    """Hold terminal exposure fixed. This counterfactual is not a drain transient."""
    p = Lesion(**lesion)
    if not trace:
        raise ValueError("Empty exposure history")
    for row in trace:
        area = row["wall_mm2"]
        lumen = row["vein_open"]
        pressure = row["pressure_mmhg"]
        if (
            type(lumen) is not bool
            or (lumen and not p.vein)
            or not (math.isfinite(area) and area >= 0)
            or not (math.isfinite(pressure) and pressure >= 0)
        ):
            raise ValueError("Inconsistent exposure")
        g = area * p.k + int(lumen) / p.resistance
        actual = g * max(0.0, p.pressure_mmhg - pressure)
        if not math.isclose(
            row["blood_ml_min"], actual, rel_tol=1.0e-9, abs_tol=1.0e-12
        ):
            raise ValueError("Rate disagrees with pressure and exposed conductance")
    return dict(
        end_mmhg=pressure,
        end_ml_min=row["blood_ml_min"],
        exposed_mm2=area,
        vein_open=lumen,
        latent_bleed_ml_min=g * p.pressure_mmhg,
        pressure_suppressed=bool(g > 0 and p.pressure_mmhg > 0 and actual == 0.0),
    )


def collect(folder, cases, version):
    for case in cases:
        record = json.loads((folder / (case.key + ".json")).read_text())
        s = audit(record, case, version)
        yield dict(
            key=case.key,
            digest=s["trace_digest"],
            time_s=s["time_s"],
            **at_release(s["lesion"], record["trace"]),
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    version = fingerprint()
    later = dict(
        engine_design=version,
        policy=sha256(Path(pressure_hold.__file__).read_bytes()).hexdigest(),
    )
    data = dict(
        task="l4-bleed/1",
        pressure_mmhg=0.0,
        original=list(collect(opts.original, design(), version)),
        supplementary=list(
            collect(opts.supplement, pressure_hold.supplements(), later)
        ),
    )
    with opts.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
