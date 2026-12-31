"""Score the two held-out thicknesses. Never fit a detector here."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


from drillbench.studio.laminotomy import PLAN
from .breath_study import practice_cases
from .breakthrough_meter import PRIMARY_SD, DELTA_MS, SENSITIVITY, measure
from .breakthrough_response import NAMES, rules, validate_geometry, verified
from .breakthrough_score import (
    COST_S,
    GAP_MM,
    THIN_MM,
    compare,
    declaration,
    mid,
    response,
    score,
    summarize,
    us,
)
from .breakthrough_signal import HZ, channels, corrected, events, rolling
from .breakthrough_trace import (
    BASE,
    EVALUATE,
    label,
    read,
    references,
    selected,
    velocity,
)
from .laminotomy_policy import ALONG


def alarms(spec, info, record, thickness):
    """Repeated alarms on the original trajectory, even if a fork already stopped."""
    arm = record["arm"]
    signals = channels(arm, ALONG)
    v = velocity(record["marker_mm"], len(arm))
    out = {"layer": declaration(info, record, thickness)}

    def assess(rule, marker, bank):
        s = corrected(bank[rule["signal"]], v if marker else None)
        return score(events(s, rule["threshold"]), info, record, thickness)

    procedures = spec["procedures"]
    for name, p in zip(NAMES, procedures, strict=True):
        for family, rule in p["settings"].items():
            if rule is not None:
                out[f"{name}.{family}"] = assess(rule, p["marker"], signals)
    # Describe the cost of a literal halving at a matched location even if
    # every useful map threshold fails the budget. This cannot enter selection.
    out["map.half"] = assess(dict(signal="fraction", threshold=0.5), False, signals)
    # Isolate the marker correction from selection of a different rule.
    bare = procedures[0]
    if bare["selected"] is not None:
        rule = bare["settings"][bare["selected"]]
        out["arm.with_marker"] = assess(rule, True, signals)
    # What if power were available only as a trailing ten-millisecond mean?
    chosen = procedures[spec["chosen"]]
    filtered = arm.copy()
    filtered[:, 6] = rolling(arm[:, 6], 5)
    rule = chosen["settings"][chosen["selected"]]
    out["chosen.smooth"] = assess(rule, chosen["marker"], channels(filtered, ALONG))
    return out


def measured_alarms(spec, info, record, thickness, seed):
    arm = record["arm"]
    primary = dict(record, arm=measure(arm, seed))
    out = alarms(spec, info, primary, thickness)
    p = spec["procedures"][spec["chosen"]]
    rule = p["settings"][p["selected"]]
    v = velocity(record["marker_mm"], len(arm)) if p["marker"] else None
    variations = {f"sd{sd:g}": dict(sd=sd) for sd in SENSITIVITY if sd != PRIMARY_SD}
    variations.update(
        late=dict(delay_ms=DELTA_MS), aligned=dict(delay_ms=DELTA_MS, align=True)
    )
    for name, settings in variations.items():
        bank = channels(measure(arm, seed, **settings), ALONG)
        s = corrected(bank[rule["signal"]], v)
        out[name] = score(events(s, rule["threshold"]), info, record, thickness)
    return out


def same(x, y):
    return float(f"{x:.9g}") == float(f"{y:.9g}")


def check_lift(info, record, reference, b):
    t = b["action_s"]
    first = info["first_s"]
    opened = first is not None and us(first) <= us(t)
    split = round(t * HZ) - 1
    if (
        b["pre_peak_mm"] != record["peak_mm"][split]
        or (b["pre_mm2"] > 0) != opened
        or b["pre_mm2"] > b["post_mm2"]
        or (opened and (b["opened_s"] is None or not same(b["opened_s"], first)))
        or ((b["first_dura_s"] is not None) != (b["peak_mm"] >= GAP_MM))
    ):
        raise ValueError("The physical branch does not reproduce the reference prefix")
    if info["outcome"] == "opened" and us(t) == us(info["time_s"]):
        for k in ("raised_mm", "peak_mm"):
            if not same(b[k], reference["lift." + k]):
                raise ValueError("Identical timing must have the same withdrawal")


def oracle(info, instant):
    """Only a real first opening has an immediate response in the archive."""
    if info["first_s"] is None:
        if instant is not None:
            raise ValueError("Impossible immediate opening")
        return None
    if not instant or not (
        same(info["first_s"], instant["first_s"])
        and 0 < instant["opened_mm2"] <= float(f"{info['opened_mm2']:.9g}") + 1.0e-8
        and instant["deepest_mm"] <= info["deepest_mm"] + 1.0e-8
    ):
        raise ValueError("Mismatch with first opening")
    peak = max(instant["deepest_mm"], instant["lift.peak_mm"])
    return dict(
        action_s=instant["first_s"],
        fallback=False,
        declared=True,
        opened=True,
        opened_mm2=instant["opened_mm2"],
        premature=False,
        unsealed_on_lift=None,
        before_lift=instant["deepest_mm"] >= GAP_MM,
        contact=peak >= GAP_MM,
        peak_mm=peak,
        raised_mm=instant["lift.raised_mm"],
    )


def mechanics(rows):
    valid = [r for r in rows if r is not None]

    def count(key):
        return sum(bool(r[key]) for r in valid)

    opened = [r for r in valid if r["opened"]]
    return dict(
        n=len(valid),
        opened=len(opened),
        declared=count("declared"),
        premature=count("premature"),
        fallback=count("fallback"),
        before_lift=count("before_lift"),
        contact=count("contact"),
        open_clear=sum(not r["contact"] for r in opened),
        target_area=sum(r["opened_mm2"] >= PLAN.need_mm2 for r in valid),
        unsealed_on_lift=count("unsealed_on_lift"),
        aperture_mm2=mid(r["opened_mm2"] for r in opened),
        peak_mm=max((r["peak_mm"] for r in valid), default=None),
        action_s=mid(r["action_s"] for r in valid if r["declared"]),
    )


def trial(j, i, ref, instant, meta, record, spec):
    fired = measured_alarms(
        spec, meta, record, practice_cases()[j.case].thickness_mm, meta["power_seed"]
    )
    branches = meta["branches"]
    motion = {"layer": response(meta, ref, None), "instant": oracle(meta, instant)}
    motion["layer"]["fallback"] = False
    for name, p in zip(NAMES, spec["procedures"], strict=True):
        b = branches.get(name)
        if b:
            check_lift(meta, record, ref, b)
            alarms_here = fired[f"{name}.{p['selected']}"]
            first = alarms_here["false"]
            idx = first[0][0] if first else alarms_here["post"]["sample"]
            if idx != b["sample"]:
                raise ValueError("Physical and reconstructed alarm times disagree")
        motion[name] = response(meta, ref, b)
    return dict(
        trial=i,
        case=j.case,
        excursion_mm=j.size,
        phase=j.phase,
        k_n_mm=j.k,
        first_s=meta["first_s"],
        thin_s=meta["thin_s"],
        first_depth_mm=meta["first_depth_mm"],
        first_dura_s=meta["first_dura_s"],
        alarms=fired,
        responses=motion,
        branches=branches,
    )


def totals(rows, methods):
    opened = [r for r in rows if r["first_s"] is not None]

    def physical(subset):
        out = {}
        for key in ("layer", *NAMES, "instant"):
            actions = [r["responses"][key] for r in subset]
            out[key] = mechanics(actions)
            if key in NAMES:
                out[key]["vs_layer"] = compare(
                    [r["responses"]["layer"] for r in subset], actions
                )
        return out

    return dict(
        n=len(rows),
        openings=len(opened),
        signals={
            k: summarize([r["alarms"][k] for r in rows], len(opened)) for k in methods
        },
        responses=physical(rows),
        paired_openings=physical(opened),
    )


def collect(folder, jobs):
    if jobs != selected("evaluate"):
        raise ValueError(
            "Report requires only the held-out pair, each condition exactly once"
        )
    spec, digest = rules()
    refs = references()
    ids = {j: i for i, j in enumerate(refs)}
    early = json.loads(BASE.read_text())["instant_rows_zero_based"]
    immediate = {
        row[0]: dict(zip(early["columns"], row, strict=True)) for row in early["rows"]
    }
    rows = []
    sensors = sha256()
    for j in jobs:
        meta, record = read(folder / "evaluate" / (label(j) + ".npz"), j, refs[j])
        validate_geometry(meta)
        verified(meta, record, spec["procedures"], digest, job=j)
        sensors.update(label(j).encode())
        for k in ("arm", "marker_mm"):
            sensors.update(record[k].astype("<f8", copy=False).tobytes())
        i = ids[j]
        rows.append(trial(j, i, refs[j], immediate.get(i), meta, record, spec))

    methods = list(rows[0]["alarms"])
    main = [
        "layer",
        *(
            f"{name}.{p['selected']}"
            for name, p in zip(NAMES, spec["procedures"], strict=True)
        ),
        "arm.with_marker",
        "chosen.smooth",
    ]
    main = [key for key in main if key in methods]
    moving = [r for r in rows if r["excursion_mm"]]
    groups = {
        "stationary_breath": [r for r in rows if not r["excursion_mm"]],
        "breathing": moving,
        "prescribed_motion": [r for r in rows if r["k_n_mm"] is None],
        "yielding": [r for r in rows if r["k_n_mm"] is not None],
        **{
            f"k={k}": [r for r in moving if r["k_n_mm"] == k] for k in (None, 5.0, 9.27)
        },
        **{case: [r for r in rows if r["case"] == case] for case in EVALUATE},
    }
    return dict(
        format="first-opening-results/2",
        shaft_sd_w=PRIMARY_SD,
        delay_ms=DELTA_MS,
        rules_sha256=digest,
        baseline_sha256=sha256(BASE.read_bytes()).hexdigest(),
        held_out_sensors_sha256=sensors.hexdigest(),
        chosen=NAMES[spec["chosen"]],
        cost_s=COST_S,
        thin_mm=THIN_MM,
        gap_mm=GAP_MM,
        target_mm2=PLAN.need_mm2,
        false_columns=["sample", "region", "receding", "thin"],
        indices="trial = breath.json primary index, sample = wrist index, both zero based",
        aggregates=totals(rows, methods),
        groups={k: totals(part, main) for k, part in groups.items()},
        rows=rows,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = collect(args.folder, selected("evaluate"))
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main()
