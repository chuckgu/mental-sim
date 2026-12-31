"""Check the submerged trial records without running the field solvers.

Integrate the time history of tissue power fractions independently of the
stepwise thermal ledger. World volume and clinical effectiveness are not
inferred from the observed colours.
"""

from argparse import ArgumentParser
from dataclasses import asdict
import json
import math
from pathlib import Path

from .rf_study import PRIOR_DIGEST, design
from .wash_runner import digest

# The source of the declared 31 trials. Do not substitute a later checkout.
SOURCE = "2fecc1abe0f5cd9c5d268cd9c0f8474cb5bdf8e1d4c3f1d0fae00cb4e139a2c7"
# Public tree 3b9882a. The launch directory has two untracked display
# helpers reachable through a deferred import. Its digest is rejected.
AMENDED_SOURCE = "154899a5f15050d49a4ad720a73b4b6ea9ae9a53016f8a5c9a3e97f16e109aaa"
# Charged intervals use the current at saturation as the lower bound on
# the convergence scale. Never mix the two limited-generator revisions.
COMMAND_SOURCE = "ef479c6b7c949629072906bc1a5b86c1c97ae921a34b5cc58eed357ba3d6bb13"
EPS = 1.0e-9


def require(ok, what):
    if not ok:
        raise ValueError(what)


def same(a, b, what):
    require(math.isfinite(a) and math.isclose(a, b, rel_tol=EPS, abs_tol=EPS), what)


def schedule(case, until_s):
    """Contiguous energized intervals in seconds, independent of controller logs."""
    if not case.watts:
        return []
    starts = (1, 20) if case.second else (1,)
    length, offsets = {
        "single": (3, (0,)),
        "three": (1, (0, 4, 8)),
        "short": (1, (0,)),
        "long": (10, (0,)),
    }[case.pattern]
    return [
        ((k + i) / 10, min(until_s, (k + i + length) / 10), case.watts)
        for k in starts
        for i in offsets
        if (k + i) / 10 < until_s - EPS
    ]


def integrate(pulses, history, *, peak_v=None):
    index = 0
    durations = []
    tissue = []
    energy = []
    for start, stop, w in pulses:
        require(index < len(history), "Pulse not solved")
        same(history[index][0], start, "Missing onset solution")
        while index < len(history) and history[index][0] < stop - EPS:
            t, share, ohm, _ = history[index]
            index += 1
            end = min(stop, history[index][0]) if index < len(history) else stop
            dt = end - t
            require(
                0 < dt <= 0.02 + EPS
                and math.isfinite(ohm)
                and ohm > 0
                and 0 <= share <= 1,
                "RF update spacing or impedance",
            )
            durations.append(dt)
            power = w if peak_v is None else min(w, (peak_v / math.sqrt(2)) ** 2 / ohm)
            tissue.append(power * share * dt)
            energy.append(power * dt)
    require(index == len(history), "Current update with power off")
    return math.fsum(energy), math.fsum(tissue), max(durations, default=0.0)


def supply_energy(pulses, supply, *, at_s=math.inf):
    """Rebuild energy from commands minus intervals above the peak voltage."""
    total = math.fsum((b - a) * w for a, b, w in pulses)
    same(supply["commanded_j"], total, "Commanded energy")
    delivered = math.fsum(max(0, min(at_s, b) - a) * w for a, b, w in pulses)
    clipped = supply["limited"]
    maximum = supply["max_ohm"]
    if not pulses:
        require(maximum is None and not clipped, "Powered interval without command")
        same(supply["peak_v"], 0, "Voltage while off")
    else:
        require(maximum is not None and 0 < maximum < math.inf, "Peak impedance")
        peak = math.sqrt(2 * pulses[0][2] * maximum)
        same(supply["peak_v"], min(190, peak), "Peak voltage")
        if clipped:
            same(max(t[2] for t in clipped), maximum, "Maximum limited resistance")
        else:
            require(peak <= 190 + EPS, "Unlogged voltage limit")
    previous = -math.inf
    duration = 0.0
    for a, b, r in clipped:
        require(
            a >= previous - EPS and 0 < b - a <= 0.02 + EPS and 0 < r < math.inf,
            "Invalid voltage-limited interval",
        )
        w = next(
            (w for start, end, w in pulses if start - EPS <= a and b <= end + EPS), 0
        )
        actual = 190**2 / (2 * r)
        require(w > actual, "Out of pulse or below the limit")
        delivered -= max(0, min(b, at_s) - a) * (w - actual)
        previous = b
        duration += b - a
    same(supply["limited_s"], duration, "Limited time")
    if at_s == math.inf:
        same(supply["delivered_j"], delivered, "Delivered energy")
    return delivered


def amendment(bundle, plan, source=AMENDED_SOURCE):
    """Either one limited build or exactly the preserved, unaffected prefix."""
    require(source in (AMENDED_SOURCE, COMMAND_SOURCE), "Unrecognized RF source")
    n = bundle["prior_count"]
    records = bundle["rows"]
    require(type(n) is int and n in (0, 19), "Wrong amendment boundary")
    for index, row in enumerate(records):
        require(
            row["source"] == (SOURCE if index < n else source),
            "Mixed RF builds",
        )
    if not n:
        require(bundle["base_replay"] is None, "Unexpected replay")
        return 0
    prefix = [
        [c.label, r["trace_digest"], r["updates_digest"]]
        for c, r in zip(plan[:n], records[:n], strict=True)
    ]
    require(digest(prefix) == PRIOR_DIGEST, "Changed pre-amendment histories")
    require(
        not any(row["supply"]["limited"] for row in records[:n]),
        "Voltage-limited history cannot be carried forward",
    )
    require(
        bundle["base_replay"]
        == {k: records[0][k] for k in ("trace_digest", "updates_digest")},
        "Mismatched base replay",
    )
    return n


def balance(e, joules):
    """Heat measured from inlet temperature. Transfers internal to a phase cancel."""
    f = e["fluid"]
    same(
        math.fsum(e[name + "_j"] for name in ("tissue", "saline", "csf")),
        joules,
        "Electrical input",
    )
    require(
        min(
            e[k]
            for k in (
                "tissue_j",
                "saline_j",
                "csf_j",
                "solid_vapor_j",
                "backing_vapor_j",
                "liquid_vapor_j",
                "liquid_condensed_j",
                "liquid_latent_j",
            )
        )
        >= -EPS,
        "Negative dose",
    )
    # Transport and outflow can reduce the remaining latent enthalpy.
    require(
        e["liquid_condensed_j"] <= e["liquid_vapor_j"] + EPS,
        "Condensation exceeds production",
    )
    added = math.fsum((joules, f["initial_j"], f["wall_j"], f["vein_j"]))
    fluid = math.fsum(
        f[k + "_j"] for k in ("liquid", "storage", "portal", "aspirated", "reverse")
    )
    solid = math.fsum((e["solid_delta_j"], e["solid_vapor_j"], e["backing_vapor_j"]))
    err = abs(added - (fluid + solid)) / max(
        abs(added), abs(fluid), abs(e["solid_delta_j"]), 1.0e-15
    )
    require(err <= 1.0e-6, "Heat balance")
    return err


def blood(h):
    released = h["blood_ml"]
    same(released, h["left_ml"] + h["right_ml"], "Sum of vessel releases")
    accounted = math.fsum(
        h[k + "_ml"] for k in ("liquid", "storage", "suction", "portal", "reverse")
    )
    err = abs(released - accounted) / max(abs(released), 1.0e-15)
    require(err <= 1.0e-6, "Blood balance")
    return err


def grade(counts, latent, dose, excess, *, air=False):
    require(
        (air or len(counts) == 4)
        and all(type(n) is int and 0 <= n <= 540 for n in counts),
        "Four spatial observations",
    )
    require(
        all(math.isfinite(v) and v >= 0 for v in (latent, dose, excess)),
        "Invalid endpoint",
    )
    dry = not air and max(counts) <= 64
    red = not air and min(counts) >= 322
    ok = latent <= 0.1
    return dict(
        finish="dry" if dry else "bleeding" if red else "unchecked",
        missed_bleed=dry and not ok,
        unnecessary_handoff=red and ok,
        unchecked=not (dry or red),
        completed=dry or red,
        followed=not air,
        below_limit=ok,
        pressure_alarm=excess > 0.0,
        nerve_alarm=dose >= 1.0,
        joint_success=dry and ok and dose < 1.0 and excess == 0.0,
    )


def detailed(row, c, profile, folder):
    """Recalculate the last view, energized intervals and loss of vascular patency."""
    import numpy as np
    from drillbench.studio.field_view import COUNTS, unpack

    record = json.loads((folder / (c.label + ".json")).read_text())
    a = record["trial"]
    log = a["trace"]
    updates = a["updates"]
    s = row["summary"]
    d = s["decision"]
    cur = d["current"]
    require(
        record["profile"] == profile
        and {k: v for k, v in a.items() if k not in ("updates", "trace")}
        == {k: v for k, v in row.items() if k not in ("supply", "source")},
        "Mixed local records",
    )
    require(
        digest(log) == row["trace_digest"] and digest(updates) == row["updates_digest"],
        "Trace digest",
    )
    require(np.count_nonzero(COUNTS) == 540, "View geometry")
    counts = [
        int((unpack(r["view"])[..., 1][COUNTS > 0] < 128).sum()) for r in log[-4:]
    ]
    if s["stop_reason"] == "finish":
        require(
            [round(10 * r["time_s"]) for r in log[-4:]] == [107, 108, 109, 110],
            "Report clock",
        )
    require(counts == row["readout"]["final_dark_cells"], "Dark bins")
    pulses = schedule(c, s["report_s"])
    q = row.get("supply")
    j, body, gap = integrate(pulses, updates, peak_v=190 if q else None)
    if q:
        end_points = iter([u[0] for u in updates[1:]] + [math.inf])
        expected = []
        for t, _, r, _ in updates:
            end = min(next(end_points), next(b for _, b, _ in pulses if t < b - EPS))
            if c.watts > 190**2 / (2 * r):
                expected.append([t, end, r])
        require(q["limited"] == expected, "Changed limited intervals")
        require(q["max_ohm"] == max((u[2] for u in updates), default=None), "Peak load")
    same(j, d["electrical_j"], "Integrated input")
    same(body, d["energy"]["tissue_j"], "Integrated tissue share")
    require(
        len(updates) == cur["evaluations"]
        and len(pulses) == cur["pulses"]
        and sum(int(u[3]) for u in updates) == cur["events"],
        "Current solves",
    )
    for i, r in enumerate(log):
        t = r["time_s"]
        same(
            r["electrical_j"],
            supply_energy(pulses, q, at_s=t)
            if q
            else sum(w * max(0, min(t, b) - a) for a, b, w in pulses),
            "Current clock",
        )
        if i:
            require(
                r["latent_bleed_ml_min"] <= log[i - 1]["latent_bleed_ml_min"] + EPS,
                "Increased unloaded rate",
            )
        if abs(t - 1.1) < EPS:
            same(r["epidural_rise_c"], row["readout"]["rise_1s_c"], "Comparison clock")
    for i in range(2):
        at = next((r["time_s"] for r in log if r["front_mm"][i] > 0), None)
        require(at == row["readout"]["first_rim_s"][i], "Coagulation onset")
    return dict(
        max_gap_ms=1000 * gap, tissue_residual_j=abs(body - d["energy"]["tissue_j"])
    )


def check(c, row, profile, folder=None):
    require(row["case"] == asdict(c), "Unplanned case")
    s = row["summary"]
    d = s["decision"]
    f = s["final"]
    require(
        s["engine"] == profile["engine"] and s["task"] == profile["task"],
        "Wrong RF task",
    )
    require(s["stop_reason"] in ("finish", "air_ingress"), "Invalid stop")
    air = s["stop_reason"] == "air_ingress"
    if not air:
        same(s["report_s"], 11.0, "Decision before release test")
    latent = d["latent_bleed_ml_min"]
    expected = grade(
        row["readout"]["final_dark_cells"],
        latent,
        f["nerve_dose"],
        f["excess_s"],
        air=air,
    )
    require(all(s[k] == v for k, v in expected.items()), "Score was changed")
    pulses = schedule(c, s["report_s"])
    if "supply" in row:
        require(row["source"] == profile["source"], "Inconsistent row build")
        joules = supply_energy(pulses, row["supply"])
        same(row["supply"]["tissue_j"], d["energy"]["tissue_j"], "Tissue delivery")
    else:
        joules = sum(w * (stop - start) for start, stop, w in pulses)
    require(
        d["nerve_dose"] <= f["nerve_dose"] + EPS
        and latent + EPS >= f["latent_bleed_ml_min"],
        "Cooling order",
    )
    errors = {}
    for z, time_s in [(d, s["report_s"]), (f, s["report_s"] + (0 if air else 20))]:
        e = z["energy"]
        h = z["hydraulics"]
        amp = z["current"]
        if profile["source"] == COMMAND_SOURCE:
            raw = amp["current_relative_error"]
            require(
                math.isfinite(raw) and 0 <= amp["error"] <= raw, "Current diagnostics"
            )
            same(raw, d["current"]["current_relative_error"], "Current after cooling")
            if not row["supply"]["limited"]:
                same(raw, amp["error"], "Unexpected change of error scale")
            else:
                maximum = row["supply"]["max_ohm"]
                ref = 190**2 / (2 * c.watts)
                require(
                    raw <= amp["error"] * maximum / ref + 1e-15,
                    "Current outside command bound",
                )
        same(z["thermal_s"], time_s, "Cooling clock")
        same(h["time_s"], time_s + 3.5, "Preparation time")
        same(
            sum(z["unloaded_ends_ml_min"]),
            z["latent_bleed_ml_min"],
            "Unloaded vessel outlets",
        )
        same(z["electrical_j"], joules, "Power schedule")
        for name in ("saline_j", "csf_j"):
            same(e[name], amp[name], "Power in liquid")
        parts = math.fsum(
            amp[n + "_j"]
            for n in ("ligament", "vessel", "bone", "fat", "nerve", "dura")
        )
        same(e["tissue_j"], parts, "Power in solids")
        if joules:
            same(amp["mean_tissue_fraction"], parts / joules, "Tissue power fraction")
        else:
            require(
                not amp["evaluations"]
                and not z["nerve_dose"]
                and not z["omega_tissue_mm3"],
                "Unpowered sham",
            )
        require(
            c.cut or not (h["blood_ml"] or z["latent_bleed_ml_min"]), "Intact control"
        )
        same(amp["electrical_pitch_mm"], 1 / 12, "Electrical resolution")
        water = max(
            h[k]
            for k in ("supply_error", "water_error", "volume_error", "network_balance")
        )
        require(
            water <= 1.0e-6 and amp["error"] <= 1.0e-7, "Flow or current convergence"
        )
        for k, v in dict(
            heat_relative=balance(e, joules),
            blood_relative=blood(h),
            water_relative=water,
            current_relative=amp["error"],
        ).items():
            errors[k] = max(errors.get(k, 0.0), v)
    if folder is not None:
        errors.update(detailed(row, c, profile, folder))
    return errors


def reconcile(bundle, folder=None, before_limit=None):
    profile = bundle["profile"]
    rows = bundle["rows"]
    plan = list(design())
    require(len(rows) == len(plan) == 31, "Incomplete submerged study")
    expected = dict(
        source=SOURCE,
        protocol="submerged-release/1",
        task="l4-bleed/3",
        engine="atlas-l4-hemostasis/2",
        rule=dict(dry_max=64, vein_min=322),
    )
    prior = dict(profile, source=SOURCE, protocol=expected["protocol"])
    prefix = 0
    versions = {
        AMENDED_SOURCE: "submerged-release/1-190V",
        COMMAND_SOURCE: "submerged-release/1-190V-command-reference",
    }
    source = profile["source"]
    if source in versions:
        expected.update(protocol=versions[source], source=source)
        prefix = amendment(bundle, plan, source)
        require(all(row.get("supply") for row in rows), "Missing supply record")
    else:
        require(
            not any("supply" in row or "source" in row for row in rows)
            and "prior_count" not in bundle
            and "base_replay" not in bundle,
            "Unexpected amendment",
        )
    require(all(profile[k] == v for k, v in expected.items()), "Incompatible profile")
    require(
        (folder is not None and prefix > 0) == (before_limit is not None),
        "Both record sets are required after amendment",
    )
    if before_limit is not None:
        # The rerun has its own timings and diagnostic fields. Compare both
        # histories, then check its raw ledger against the original supply.
        replay = json.loads((folder / (plan[0].label + ".json")).read_text())["trial"]
        key = bundle["base_replay"]
        require(all(replay[k] == v for k, v in key.items()), "Changed replay histories")
        rerun = {k: v for k, v in replay.items() if k not in ("trace", "updates")}
        rerun.update(supply=rows[0]["supply"], source=source)
        check(plan[0], rerun, profile, folder)
    errors = {}
    for i, (c, row) in enumerate(zip(plan, rows, strict=True)):
        build, root = (prior, before_limit) if i < prefix else (profile, folder)
        for k, v in check(c, row, build, root).items():
            errors[k] = max(errors.get(k, 0.0), v)
    return dict(trials=len(rows), checked_traces=folder is not None, maxima=errors)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--before-limit", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            reconcile(
                json.loads(args.bundle.read_text()), args.records, args.before_limit
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
