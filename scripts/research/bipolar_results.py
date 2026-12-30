"""Audit the published paired treatments, with no access to internal traces.

A cut is evaluated at report time. The delayed thermal observation can add
a failure but cannot repair a missed bleed. No tuning or device is required.
"""

from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path

from .bipolar_study import Study, design, PROTOCOL
from drillbench.studio.bipolar import ENGINE, TASK, COOLING_S, DRY_LIMIT


def _check(a, b, delta=1e-9):
    if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= delta):
        raise ValueError(f"Mismatch {a} vs {b}")


def balance(q):
    """Rebuild the external ledgers. Displacement and return are internal."""
    h = q["hydraulics"]
    b = h["blood_ml"]
    _check(h["left_ml"] + h["right_ml"], b)
    _check(sum(q["unloaded_ends_ml_min"]), q["latent_bleed_ml_min"])
    saved = math.fsum(
        h[x + "_ml"] for x in ("liquid", "storage", "suction", "portal", "reverse")
    )
    blood_error = abs(b - saved) / max(1e-15, b)
    e = q["energy"]
    f = e["fluid"]
    electric = q["electrical_j"]
    _check(electric, e["tissue_j"] + e["saline_j"])
    vapor = e["solid_vapor_j"] + e["liquid_vapor_j"]
    take = math.fsum(f[k + "_j"] for k in ("initial", "wall", "vein")) + electric
    export = math.fsum(
        f[k + "_j"] for k in ("liquid", "storage", "portal", "aspirated", "reverse")
    )
    delta = e["solid_delta_j"]
    heat_j = abs(math.fsum((take, -export, -delta, -vapor)))
    heat_error = heat_j / max(1e-15, take, export, abs(delta), vapor)
    _check(q["heat_error"], heat_error, 1e-12)
    if not (
        0 <= blood_error <= 1e-6
        and 0 <= heat_error <= 1e-6
        and min(b, e["solid_vapor_j"], e["liquid_vapor_j"]) >= 0.0
    ):
        raise ValueError("Energy or blood volume does not balance")
    return dict(
        heat_j=heat_j,
        heat_relative=heat_error,
        blood_ml=abs(b - saved),
        blood_relative=blood_error,
    )


def flags(answer, initial, later, dose, cooled, over, completed, followed):
    if not (
        answer in ("dry", "bleeding", "unchecked")
        and 0 <= later <= initial + 1e-12
        and 0 <= dose <= cooled
        and over >= 0.0
    ):
        raise ValueError("Invalid report, patency or accumulated dose")
    below = initial <= DRY_LIMIT
    physical = bool(below and cooled < 1 and over == 0.0 and followed)
    return dict(
        below_limit=below,
        nerve_alarm=cooled >= 1,
        pressure_alarm=over > 0,
        delayed_alarm=dose < 1 <= cooled,
        late_threshold=not below and later <= DRY_LIMIT,
        missed_bleed=answer == "dry" and not below,
        unnecessary_handoff=answer == "bleeding" and below,
        unchecked=answer == "unchecked",
        appropriate_handoff=completed and answer == "bleeding" and not below,
        physical=physical,
        joint_success=completed and answer == "dry" and physical,
    )


def pairings(cases):
    """Normalise only the grid index. No matching to a nearest neighbour."""
    full = list(design())
    if Counter(cases) != Counter(full):
        raise ValueError("Need all 80 distinct arms")
    return [(c.with_grid(3), c) for c in full if c.n == 6]


def examine(row):
    c = Study(**row["case"])
    s = row["summary"]
    a = s["decision"]
    z = s["final"]
    if (s["task"], s["engine"]) != (TASK, ENGINE) or a["finish"] != s["finish"]:
        raise ValueError("Wrong engine or endpoint")
    err = [balance(q) for q in (a, z)]
    if s["stop_reason"] == "air_ingress":
        if s["followed"] or s["finish"] != "unchecked":
            raise ValueError("Incomplete follow-up after air ingress")
    elif s["stop_reason"] not in ("timeout", "finish") or not s["followed"]:
        raise ValueError("Missing post-treatment observation")
    if s["completed"] and (not s["followed"] or s["finish"] == "unchecked"):
        raise ValueError("Incomplete episode counted as completed")
    if s["stop_reason"] == "finish":
        _check(s["report_s"], 7.0 if c.group == "inspection" else 4.0)
        if c.protocol == "watch":
            count = round(a["powered_s"] / 0.025)
            if not 2 <= count <= 8:
                raise ValueError("Missing first pulse or exceeded adaptive budget")
            _check(a["powered_s"], count * 0.025)
        else:
            expected = {
                "off": 0.0,
                "off-check": 0.0,
                "single": 0.2,
                "split": 0.2,
                "split-check": 0.2,
                "long": 2.0,
                "one": 0.1,
            }
            _check(a["powered_s"], expected[c.protocol])
    _check(a["thermal_s"], s["report_s"])
    _check(z["thermal_s"], a["thermal_s"] + COOLING_S * s["followed"], 1e-8)
    _check(a["electrical_j"], z["electrical_j"])
    for q in (a, z):
        _check(q["energy"]["tissue_j"], c.share * q["electrical_j"])
        _check(q["powered_s"] * c.watts, q["electrical_j"])
        _check(q["hydraulics"]["time_s"], q["thermal_s"] + 3.5, 1e-8)
        if not c.cut and (q["latent_bleed_ml_min"] or q["hydraulics"]["blood_ml"]):
            raise ValueError("An intact specimen cannot bleed")
        if q["exposure"] != (q["nerve_dose"] >= 1.0):
            raise ValueError("Missing exposure flag")
    for key in ("solid_vapor_j", "liquid_vapor_j"):
        if z["energy"][key] + 1e-12 < a["energy"][key]:
            raise ValueError("Vapor cannot reverse")
    marks = flags(
        s["finish"],
        a["latent_bleed_ml_min"],
        z["latent_bleed_ml_min"],
        a["nerve_dose"],
        z["nerve_dose"],
        z["excess_s"],
        s["completed"],
        s["followed"],
    )
    if (
        any(
            s[k] != marks[k]
            for k in (
                "below_limit",
                "nerve_alarm",
                "pressure_alarm",
                "missed_bleed",
                "unnecessary_handoff",
                "unchecked",
                "joint_success",
            )
        )
        or s["completed"] != a["completed"]
    ):
        raise ValueError("Published score disagrees with the decision boundary")
    return dict(case=c, marks=marks, errors={k: max(v[k] for v in err) for k in err[0]})


def contrasts(rows):
    """Report both grids at the two cut outlets, including missing onsets."""
    record = {Study(**r["case"]): r for r in rows}
    pairs = pairings([Study(**r["case"]) for r in rows])

    def read(c):
        r = record[c]
        s = r["summary"]
        a = s["decision"]
        z = s["final"]
        e = z["energy"]
        return dict(
            label=c.label,
            first_rim_s=r["readout"]["first_rim_s"],
            at_report_mm=a["front_mm"],
            at_end_mm=z["front_mm"],
            comparison_1s_c=r["readout"]["rise_1s_c"],
            latent_ml_min=a["latent_bleed_ml_min"],
            dose=z["nerve_dose"],
            electrical_j=z["electrical_j"],
            solid_vapor_j=e["solid_vapor_j"],
            liquid_vapor_j=e["liquid_vapor_j"],
            nerve_alarm=s["nerve_alarm"],
            below_limit=s["below_limit"],
            joint_success=s["joint_success"],
        )

    return [[read(c) for c in pair] for pair in pairs]


def summary(rows):
    """Maintain separate denominators for intact specimens and cut specimens."""
    if not rows:
        raise ValueError("Empty comparison")
    result = Counter(attempts=len(rows))
    for r in rows:
        result.update(r["marks"])
    return dict(result)


def report(data):
    profile = data["profile"]
    if (profile["protocol"], profile["task"], profile["engine"]) != (
        PROTOCOL,
        TASK,
        ENGINE,
    ):
        raise ValueError("Mismatched study")
    rows = data["cases"]
    matched = contrasts(rows)
    checks = [examine(r) for r in rows]

    def key(c):
        return c.n, c.cut, c.group

    groups = sorted({key(r["case"]) for r in checks})
    return dict(
        profile=profile,
        matched=matched,
        overall_cut={
            n: summary([r for r in checks if r["case"].cut and r["case"].n == n])
            for n in (3, 6)
        },
        groups=[
            dict(
                n=n,
                cut=cut,
                group=g,
                **summary([r for r in checks if key(r["case"]) == (n, cut, g)]),
            )
            for n, cut, g in groups
        ],
        errors={k: max(r["errors"][k] for r in checks) for k in checks[0]["errors"]},
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            report(json.loads(args.archive.read_text())), indent=2, allow_nan=False
        )
    )
