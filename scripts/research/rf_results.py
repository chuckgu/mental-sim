"""Publish paired RF endpoints after independent reconciliation of the 31 trials."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

from .rf_reconcile import reconcile


def summarize(row):
    """Keep the locked report, the cooled outcome and controls distinct."""
    c, s = row["case"], row["summary"]
    r = row["readout"]
    d, z = s["decision"], s["final"]
    heat = z["energy"]
    input_j = d["electrical_j"]
    observed = s["followed"]
    below = s["below_limit"]
    early = d["nerve_dose"]
    alarm = s["nerve_alarm"]
    pulse_1s = c["pattern"] == "long" and math.isclose(
        d["site_time_s"][0], 1.0, abs_tol=1.0e-8
    )
    return dict(
        case=c,
        input_j=input_j,
        commanded_j=row.get("supply", {}).get("commanded_j", input_j),
        max_ohm=row.get("supply", {}).get("max_ohm"),
        limited_s=row.get("supply", {}).get("limited_s", 0.0),
        tissue_fraction=heat["tissue_j"] / input_j if input_j else None,
        saline_fraction=heat["saline_j"] / input_j if input_j else None,
        phase_j=[heat[k + "_vapor_j"] for k in ("solid", "backing", "liquid")],
        condensed_j=heat["liquid_condensed_j"],
        flow_ml_min=d["on_inlet_ml_min"],
        liquid_1mm_c=d["liquid_peak_c"],
        rise_after_1s_power_c=r["rise_1s_c"] if pulse_1s else None,
        latent_ml_min=d["latent_bleed_ml_min"],
        cooled_latent_ml_min=z["latent_bleed_ml_min"] if observed else None,
        released_ml=d["hydraulics"]["blood_ml"],
        first_rim_s=r["first_rim_s"],
        front_mm=d["front_mm"],
        cooled_front_mm=z["front_mm"] if observed else None,
        below_limit_s=r["below_limit_s"],
        dark=r["final_dark_cells"],
        early_dose=early,
        end_dose=z["nerve_dose"],
        delayed_alarm=observed and early < 1.0 and alarm,
        late_threshold=observed and not below and z["latent_bleed_ml_min"] <= 0.1,
        combined_physics=observed and below and not alarm and not s["pressure_alarm"],
        **{
            k: s[k]
            for k in (
                "followed",
                "finish",
                "below_limit",
                "nerve_alarm",
                "pressure_alarm",
                "missed_bleed",
                "unnecessary_handoff",
                "unchecked",
                "joint_success",
            )
        },
    )


def _difference(a, b):
    return None if a is None or b is None else b - a


def pair(coarse, fine):
    a, b = coarse["case"], fine["case"]
    if a["n"] != 3 or b != dict(a, n=6):
        raise ValueError("Only matched 1/3 and 1/6 mm releases can be compared")

    def at_both(k):
        return [_difference(x, y) for x, y in zip(coarse[k], fine[k], strict=True)]

    return dict(
        key=a["key"],
        front_delta_mm=at_both("front_mm"),
        onset_delta_s=at_both("first_rim_s"),
        latent_delta_ml_min=_difference(coarse["latent_ml_min"], fine["latent_ml_min"]),
        changed_threshold=coarse["below_limit"] != fine["below_limit"],
        changed_finish=coarse["finish"] != fine["finish"],
        changed_nerve_alarm=coarse["nerve_alarm"] != fine["nerve_alarm"],
        changed_success=coarse["joint_success"] != fine["joint_success"],
    )


def counts(rows):
    if len({(r["case"]["cut"], r["case"]["n"]) for r in rows}) != 1:
        raise ValueError("Expected one nonempty stratum by incision and resolution")
    return dict(
        trials=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "followed",
                "below_limit",
                "nerve_alarm",
                "pressure_alarm",
                "missed_bleed",
                "unnecessary_handoff",
                "unchecked",
                "combined_physics",
                "joint_success",
                "late_threshold",
                "delayed_alarm",
            )
        },
    )


def results(bundle):
    audit = reconcile(bundle)
    rows = [summarize(x) for x in bundle["rows"]]
    coarse = {r["case"]["key"]: r for r in rows if r["case"]["n"] == 3}
    fine = [r for r in rows if r["case"]["n"] == 6]
    return dict(
        source=bundle["profile"]["source"],
        audit=audit,
        strata={
            "cut_3": counts([r for r in coarse.values() if r["case"]["cut"]]),
            "intact_3": counts([r for r in coarse.values() if not r["case"]["cut"]]),
            "cut_6": counts(fine),
        },
        resolutions=[pair(coarse[r["case"]["key"]], r) for r in fine],
        rows=rows,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            results(json.loads(args.bundle.read_text())), allow_nan=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
