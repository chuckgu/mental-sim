"""Paired comparisons using the already known precision inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json

from drillbench.studio.competition import protocol
from drillbench.studio.core import Runtime, check
from drillbench.studio.intervention import evaluate, RULES, LABELS
from drillbench.studio.rig import Rig


def trial(args):
    spec, policy, under = args
    e = Runtime()
    rig = Rig.from_json(spec["rig"])
    p = e.open(spec["case"], policy, spec["lag"], rig=rig)
    if under:
        # Change only the declared observation bound. Keep every source request.
        source = p
        tape = [r["request"] for r in e.trace(p, 0)[1:]]
        p = e.record(spec["case"], spec["lag"], replace(rig, uncertainty=0.2), tape)
        check(p["paths"] == source["paths"])
    doc = dict(project=p, tick=0, index=0, compare=0)
    return [
        dict(
            trial=spec["trial"],
            policy=policy,
            understated=under,
            **evaluate(e, doc, rule=rule)["report"],
        )
        for rule in (RULES if not under else ("clearance",))
    ]


def summarize(rows):
    return dict(
        pairs=len(rows),
        events_before=sum(r["before"]["violation"] for r in rows),
        events_after=sum(r["after"]["violation"] for r in rows),
        qualified_before=sum(r["before"]["qualified"] for r in rows),
        qualified_after=sum(r["after"]["qualified"] for r in rows),
        qualification_lost=sum(r["qualification_lost"] for r in rows),
        triggered=sum(r["decision"] is not None for r in rows),
        already_occurred=sum(
            r["response"]["occurred_before_request"] for r in rows if r["response"]
        ),
        during_lag=sum(
            r["response"]["occurred_in_queue"] for r in rows if r["response"]
        ),
        **{label: sum(r["outcome"] == label for r in rows) for label in LABELS},
    )


def report(workers):
    track = protocol("precision")
    trials = track["trials"]
    policies = ("rig_goal", "rig_access", "rig_envelope")
    jobs = list(product(trials, policies, (False,))) + [
        (t, "rig_goal", True) for t in trials if t["variant"] != "nominal"
    ]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(trial, jobs) for r in batch]
    groups = []
    for policy, rule in product(policies, RULES):
        subset = [
            r
            for r in rows
            if r["policy"] == policy and r["rule"] == rule and not r["understated"]
        ]
        groups.append(dict(policy=policy, rule=rule, **summarize(subset)))
    sensitivity = []
    for under in (False, True):
        subset = [
            r
            for r in rows
            if r["policy"] == "rig_goal"
            and r["rule"] == "clearance"
            and r["understated"] == under
            and "nominal" not in r["trial"]
        ]
        sensitivity.append(dict(bound_mm=0.2 if under else 0.8, **summarize(subset)))
    return dict(
        engine=track["engine"],
        precision_inputs=track["fingerprint"],
        note="Simulation on four known CTs. Repeated interventions on the same requests are paired comparisons. No clinical inference.",
        groups=groups,
        bound_sensitivity=sensitivity,
        pairs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    print(json.dumps(report(parser.parse_args().workers), indent=2, allow_nan=False))
