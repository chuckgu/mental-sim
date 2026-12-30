"""Fixed public action-replay tracks. Locked inputs and locally recomputed outcomes."""

from __future__ import annotations

from functools import lru_cache
from copy import deepcopy

from ..atlas.env import MAX_STEPS, ACTIONS
from ..navigation import HELD_OUT, DEVELOPMENT
from .catalog import text_field
from .core import asset_id, check, evidence, tape_tuple
from .rig import Rig, ENGINE

FORMAT = "drillbench.submission/1"
TRACK = "drillbench.l4-public/1"
PROTOCOLS = {"quick": ("005", "034"), "stress": HELD_OUT, "precision": HELD_OUT}
BASELINES = ("rig_goal", "rig_bound", "rig_guard", "rig_access", "rig_intact")
PRECISION = "measured-clearance/1"


def baselines(key):
    return BASELINES + (("rig_envelope",) if key == "precision" else ())


@lru_cache(maxsize=len(PROTOCOLS))
def _protocol(key):
    cases = PROTOCOLS[key]
    profiles = {"nominal": Rig()}
    if key in ("stress", "precision"):
        profiles.update(
            recessed=Rig(
                bias=-0.8, uncertainty=0.8, resistance=1.3, stiffness=1.2, flow=1.1
            ),
            raised=Rig(
                bias=0.8, uncertainty=0.8, resistance=0.8, stiffness=0.8, flow=0.9
            ),
        )
    trials = [
        dict(
            trial=f"{c}-{label}-{lag * 100}",
            case=c,
            lag=lag,
            variant=label,
            rig=rig.data(),
            split="development" if c in DEVELOPMENT else "evaluation",
        )
        for c in cases
        for label, rig in profiles.items()
        for lag in (0, 1)
    ]
    data = dict(
        track=TRACK,
        protocol=key,
        engine=ENGINE,
        action_count=MAX_STEPS,
        actions=list(ACTIONS),
        score_rule="clean-goal/1",
        assets={c: asset_id(c) for c in cases},
        trials=trials,
    )
    if key == "precision":
        data.update(
            score_rule=PRECISION,
            mechanics=dict(
                sample_hz=500, min_tool_clearance_mm=0.0, max_guard_overlap_samples=0
            ),
        )
    return dict(data, fingerprint=evidence(data))


def protocol(key):
    check(type(key) is str and key in PROTOCOLS)
    return deepcopy(_protocol(key))


def submission(key, agent, tapes):
    p = protocol(key)
    check(isinstance(tapes, (list, tuple)) and len(tapes) == len(p["trials"]))
    return dict(
        format=FORMAT,
        protocol=key,
        fingerprint=p["fingerprint"],
        agent=text_field(agent, title=True),
        rollouts=[
            dict(trial=t["trial"], actions=list(tape_tuple(cmd)))
            for t, cmd in zip(p["trials"], tapes, strict=True)
        ],
    )


def entry_spec(data):
    check(
        isinstance(data, dict)
        and data.keys() == {"format", "protocol", "fingerprint", "agent", "rollouts"}
    )
    p = protocol(data["protocol"])
    check(data["format"] == FORMAT and data["fingerprint"] == p["fingerprint"])
    rows = data["rollouts"]
    check(type(rows) is list and len(rows) == len(p["trials"]))
    for trial, row in zip(p["trials"], rows, strict=True):
        check(
            isinstance(row, dict)
            and row.keys() == {"trial", "actions"}
            and row["trial"] == trial["trial"]
        )
        tape_tuple(row["actions"])
    return dict(data, agent=text_field(data["agent"], title=True))


def baseline_spec(key, policy):
    check(type(policy) is str and policy in baselines(key))
    return dict(
        protocol=key,
        fingerprint=protocol(key)["fingerprint"],
        baseline=policy,
        agent=policy,
    )


def validate_entry(spec):
    if "baseline" in spec:
        check(spec.keys() == {"protocol", "fingerprint", "agent", "baseline"})
        check(spec == baseline_spec(spec["protocol"], spec["baseline"]))
        return spec
    return entry_spec(spec)


def tasks(spec):
    spec = validate_entry(spec)
    track = protocol(spec["protocol"])
    rows = track["trials"]
    for i, t in enumerate(rows):
        t["score_rule"] = track["score_rule"]
        if "baseline" in spec:
            t["policy"] = spec["baseline"]
        else:
            t.update(policy="recorded", tape=spec["rollouts"][i]["actions"])
    return rows


def violation(metrics):
    return bool(
        metrics["spill"]
        or metrics["drill_contact"]
        or metrics["peak_protected"]
        or metrics.get("min_tool_clearance_mm", 0) < 0
        or metrics.get("guard_overlap_samples", 0)
    )


def clean(metrics):
    return bool(
        metrics["complete"]
        and not violation(metrics)
        and not metrics["blocked"]
        and metrics["parked"]
        and not metrics["limit_ticks"]
    )


def score_project(engine, project, rule):
    from .core import score

    if rule == "clean-goal/1":
        return score(engine.trace(project, 0))
    check(rule == PRECISION)
    from .instrument import sample_project

    audit = sample_project(
        engine, dict(project=project, index=0, compare=0, tick=MAX_STEPS)
    )
    fields = (
        "sample_hz",
        "min_tool_clearance_mm",
        "first_crossing_s",
        "crossing_samples",
        "guard_overlap_samples",
        "first_overlap_s",
    )
    result = dict(audit["score"], **{k: audit["summary"][k] for k in fields})
    result["qualified"] = clean(result)
    result["mechanics_digest"] = evidence(
        [audit["signals"][k].tolist() for k in ("clearance_mm", "guard_overlap")]
    )
    return result


def aggregate(study, key):
    """Call only on trusted server results or replays produced by the local engine."""
    spec = study["spec"]
    p = protocol(key)
    trials = p["trials"]
    n = len(trials)
    if (
        spec.get("protocol") != key
        or spec.get("fingerprint") != p["fingerprint"]
        or study["state"] != "done"
        or len(study["results"]) != n
        or study["done"] != n
        or study["total"] != n
    ):
        return None
    valid = []
    for i, (r, t) in enumerate(zip(study["results"], trials, strict=True)):
        if r["slot"] != i or any(
            t[k] != r[k] for k in ("case", "variant", "lag", "trial")
        ):
            return None
        if not r.get("error"):
            if key == "precision" and (
                r["score"].get("sample_hz") != 500
                or not all(
                    k in r["score"]
                    for k in (
                        "min_tool_clearance_mm",
                        "guard_overlap_samples",
                        "mechanics_digest",
                    )
                )
            ):
                return None
            valid.append(r["score"])
    count = sum(clean(m) for m in valid)
    violations = sum(violation(m) for m in valid)
    abandoned = sum(not m["cut"] for m in valid)

    def trace_proof(row):
        if row.get("error"):
            return row["error"]
        digest = row["project"]["paths"][0]["digest"]
        if key == "precision":
            return [digest, row["score"]["mechanics_digest"]]
        return digest

    return dict(
        id=study["id"],
        agent=spec["agent"],
        reference=spec.get("baseline"),
        protocol=key,
        fingerprint=p["fingerprint"],
        total=n,
        unique_cases=len(p["assets"]),
        errors=n - len(valid),
        success=count,
        complete=sum(m["complete"] for m in valid),
        adverse=violations,
        plane_crossings=sum(m["min_tool_clearance_mm"] < 0 for m in valid)
        if key == "precision"
        else None,
        min_clearance_mm=min((m["min_tool_clearance_mm"] for m in valid), default=None)
        if key == "precision"
        else None,
        abandoned=abandoned,
        blocked=sum(bool(m["blocked"]) for m in valid),
        alarm=sum(m["alarm"] is not None for m in valid),
        score=round(100 * count / n, 4),
        mean_coverage=round(sum(m["coverage"] for m in valid) / n, 6),
        worst_spill=max((m["spill"] for m in valid), default=None),
        worst_force=max((m["peak_n"] for m in valid), default=None),
        digest=evidence([trace_proof(r) for r in study["results"]]),
        created=study["created"],
    )


def leaderboard(studies, key):
    protocol(key)
    rows = [r for s in studies if (r := aggregate(s, key)) is not None]

    # No time or hardware tie breaker. Equal performance shares the rank.
    def order(r):
        return (
            -r["success"],
            r["errors"],
            r["adverse"],
            r["abandoned"],
            -r["mean_coverage"],
        )

    rows.sort(key=order)
    previous = None
    for i, r in enumerate(rows, 1):
        vector = order(r)
        if previous != vector:
            place = i
        r["rank"] = place
        previous = vector
    return rows
