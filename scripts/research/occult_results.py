"""Reconstruct the four end decisions and time control from frozen clocks."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import mean

from drillbench.studio import occult as oc
from .occult_policy import POLICIES, ALL_ENDINGS, PRIMARY_S, FINAL_S, classify
from .occult_area import Occlusion, Bounds
from . import occult_dust, occult_drain
from .occult_runs import Arm, design, profile, public_digest, read, observe
from .ledgers import verify_fluid, verify_ports
from .unloading import at_release, sight
from .wash_series import recovery
from .wash_runner import digest


def aggregate(rows):
    """No conditional denominators. A completed decision may still be wrong."""
    miss = sum(x["missed_bleed"] for x in rows)
    extra = sum(x["unnecessary_handoff"] for x in rows)
    risk = sum(x["latent_bleed_ml_min"] > oc.DRY_LIMIT for x in rows)
    return dict(
        attempts=len(rows),
        at_risk=risk,
        dry=len(rows) - risk,
        missed_bleed=miss,
        unnecessary_handoff=extra,
        unchecked=sum(x["unchecked"] for x in rows),
        completed=sum(x["completed"] for x in rows),
        correct_completed=sum(
            x["completed"] and not x["missed_bleed"] and not x["unnecessary_handoff"]
            for x in rows
        ),
        reached_clearance=sum(x["cleared_s"] is not None for x in rows),
        requested=sum(x["hemostasis_s"] is not None for x in rows),
        failures=sum(x["failure"] is not None for x in rows),
        pressure_violations=sum(x["pressure_above_37_s"] > 0 for x in rows),
        over_37_s=math.fsum(x["pressure_above_37_s"] for x in rows),
        peak_mmhg=max(x["max_pressure_mmhg"] for x in rows),
        mean_blind_s=mean(x["blind_cutting_s"] for x in rows),
        mean_blood_ml=mean(x["blood_ml"] for x in rows),
        recovery=recovery([x["recovery_s"] for x in rows]),
        recovery_q1=recovery([x["combined_q1_recovery_s"] for x in rows]),
    )


def decide_at_23(ending, trace, mode):
    if trace[-1]["time_s"] != PRIMARY_S or ending not in ("image", "refer"):
        raise ValueError("Expected a decision at 23 s")
    if ending == "refer":
        return "bleeding"
    return classify([observe(r, mode) for r in trace[-4:]]).status


def spatial(s, trace, rule):
    """Retain the original pressure path, failures and immediate handoffs."""
    if s["stop_reason"] != "finish":
        return s, None
    frames = Occlusion(rule)
    for r in trace:
        if r["time_s"] >= PRIMARY_S:
            frames.update(observe(r, s["mode"]))
    if frames.growth is None:
        raise ValueError("Incomplete 10 Hz movie or invalid clamp")
    status = frames.report().status
    return oc.adjudicate(s, status, "finish"), dict(
        first=frames.counts[0], last=frames.counts[-1], increase=frames.growth
    )


def check_end(s, last):
    decision = last.get("terminal_action")
    if s["failure"]:
        expected = oc.adjudicate(s, "unchecked", s["failure"])
        if decision is not None or not last["failed"]:
            raise ValueError("A failed attempt cannot acquire a finishing action")
    elif decision is None:
        if s["time_s"] != oc.DURATION_US / 1e6:
            raise ValueError("Missing finish before timeout")
        expected = oc.adjudicate(s, "unchecked", "timeout")
    elif decision.get("hemostasis"):
        if s["hemostasis_s"] != s["time_s"]:
            raise ValueError("Handoff is not immediate")
        expected = oc.adjudicate(s, "bleeding", "hemostasis")
    else:
        expected = oc.adjudicate(s, decision["status"], "finish")
    if s != expected:
        raise ValueError("Inconsistent terminal decision")
    return True


def pair_wait(arm, base, wait):
    if arm.strategy != "fixed50" or arm.wait or base["prefix"] != wait["prefix"]:
        raise ValueError("Different time control history")

    def before(record):
        r = record["before"]
        return (
            None if r is None else digest({k: v for k, v in r.items() if k != "wall_s"})
        )

    if before(base) != before(wait):
        raise ValueError("Branches started from different states")


def audit(arm, s, trace):
    scene = arm.fixture.scenario()
    rig = oc.Rig(r_out=scene.r_out)
    last = trace[-1]
    if (
        s["engine"] != oc.ENGINE
        or s["task"] != oc.TASK
        or s["mode"] != arm.policy().mode
        or s["circuit"] != asdict(rig)
        or s["lesion"] != asdict(scene.lesion)
        or s["resolution"]["offset_s"] != scene.offset_ms * 0.001
        or s["samples"] != len(trace)
        or last["time_s"] != s["time_s"]
        or bool(s["failure"]) != last["failed"]
        or s["pressure_above_37_s"] != last["pressure_above_37_s"]
        or s["blind_cutting_s"] != last["blind_cutting_s"]
        or s["end_floor_visible"] != last["floor_visible"]
        or s["end_pressure_mmhg"] != last["pressure_mmhg"]
        or s["end_blood_ml_min"] != last["blood_ml_min"]
        or s["cut_complete"] != (s["off_s"] is not None)
        or not math.isclose(
            s["blood_ml"], last["blood_ml"], abs_tol=1.0e-12, rel_tol=1.0e-6
        )
        or max(
            s["max_material_relative"],
            s["max_flow_relative"],
            s["relative_flow"],
            s["blood"]["relative"],
            s["blood"]["volume_error"],
            s["blood"]["dose_error"],
        )
        > 1.0e-6
    ):
        raise ValueError(f"Pressure run failed audit at {arm.label}")
    for i, r in enumerate(trace):
        if abs(r["time_s"] - i * 0.1) > 1.0e-8 and not (
            r["failed"]
            and i == len(trace) - 1
            and (i - 1) * 0.1 - 1.0e-8 <= r["time_s"] <= i * 0.1
        ):
            raise ValueError("Missing clock")
    release = at_release(s["lesion"], trace)
    if not math.isclose(
        release["latent_bleed_ml_min"], s["latent_bleed_ml_min"], rel_tol=1.0e-12
    ):
        raise ValueError("Wrong unloaded rate")
    return dict(
        ports=verify_ports(trace, rig),
        fluid=verify_fluid(trace, rig.compliance),
        release=release,
        sight=sight(s, trace),
    )


def compact(s):
    keys = (
        "time_s",
        "cut_complete",
        "cleared_s",
        "removed_mm3",
        "planned_mm3",
        "pause_s",
        "hemostasis_s",
        "failure",
        "max_pressure_mmhg",
        "end_pressure_mmhg",
        "pressure_above_37_s",
        "blind_cutting_s",
        "blood_ml",
        "end_blood_ml_min",
        "end_floor_visible",
        "recovery_s",
        "combined_q1_recovery_s",
        "latent_bleed_ml_min",
        "finish",
        "stop_reason",
        "missed_bleed",
        "unnecessary_handoff",
        "unchecked",
        "completed",
    )
    return {k: s[k] for k in keys}


def extract(arm, body, rule):
    run = body["record"]
    s, trace, before = run["final"], run["trace"], run["before"]
    check_end(s, trace[-1])
    end = "wait" if arm.wait else "release"
    if s["stop_reason"] == "finish" and s["time_s"] != FINAL_S:
        raise ValueError("Changed final clock")
    if (before is not None) != (s["time_s"] > PRIMARY_S):
        raise ValueError("No matched inspection state")
    prefix = [r for r in trace if r["time_s"] <= PRIMARY_S]
    results = {end: compact(s)}
    for name in ("image", "refer"):
        if arm.wait:
            break
        if before is None:
            results[name] = compact(s)
        else:
            report = decide_at_23(name, prefix, s["mode"])
            results[name] = compact(oc.adjudicate(before, report, "finish"))
    area = None
    if not arm.wait:
        updated, area = spatial(s, trace, rule)
        results["area"] = compact(updated)
    components = None
    drain = None
    if s["stop_reason"] == "finish":
        if not arm.wait:
            drain = occult_drain.inspect(
                trace, oc.Rig(r_out=arm.fixture.r_out), s["lesion"]
            )
        components = occult_dust.attribution(
            trace, rule, None if arm.wait else results["area"]["finish"]
        )
    return dict(
        components=components,
        drain=drain,
        area=area,
        fixture=asdict(arm.fixture),
        offset_ms=arm.fixture.scenario().offset_ms,
        strategy=arm.strategy,
        mode=s["mode"],
        executed=body["executed"],
        prefix=digest(prefix),
        observations=public_digest(prefix),
        history=digest(trace),
        results=results,
        before=None
        if before is None
        else dict(**audit(arm, before, prefix), wall_s=before["wall_s"]),
        audit=audit(arm, s, trace),
        skip_fraction=s["skip_fraction"],
        wall_s=s["wall_s"],
        cell_drift=s["blood"]["max_cell_volume_drift"],
        max_flow_relative=s["max_flow_relative"],
        volume_error=s["blood"]["volume_error"],
    )


def build(root, version, rule):
    data = []
    fixed = {}
    for arm in design():
        item = extract(arm, read(root, arm, version), rule)
        if arm.wait:
            pair_wait(Arm(arm.fixture, "fixed50"), fixed[arm.fixture], item)
        elif arm.strategy == "fixed50":
            fixed[arm.fixture] = item
        data.append(item)
    tables = []
    for strategy in POLICIES:
        for name in (*ALL_ENDINGS, "wait"):
            if name == "wait" and strategy != "fixed50":
                continue
            matches = [
                r for r in data if r["strategy"] == strategy and name in r["results"]
            ]
            if len(matches) != 18:
                raise ValueError("Expected all fixtures")
            rows = [r["results"][name] for r in matches]
            by_outlet = {
                str(k): aggregate(
                    [r["results"][name] for r in matches if r["fixture"]["r_out"] == k]
                )
                for k in oc.OUTLETS
            }
            tables.append(
                dict(
                    strategy=strategy,
                    ending=name,
                    **aggregate(rows),
                    **(
                        dict(attribution=occult_dust.table(matches))
                        if name == "area"
                        else {}
                    ),
                    by_outlet=by_outlet,
                )
            )
    return dict(
        profile=version,
        area_rule=asdict(rule) if isinstance(rule, Bounds) else None,
        separation="separated" if isinstance(rule, Bounds) else "indistinguishable",
        executions=len({r["executed"] for r in data}),
        comparisons=tables,
        records=data,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from .occult_fit import frozen

    result = build(args.folder, profile(), frozen())
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
