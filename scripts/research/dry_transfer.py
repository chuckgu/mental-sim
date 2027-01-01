"""Can tuning two cuts on the CPU improve the original follow policy?

Predeclared before the first training rollout. Each of six settings sees the same 24
demo patients once. Prefer fewer harmful cases, then more successes, then
less time (charge 120 s for each unsuccessful case), then the listed order.
Freeze this choice. No evaluation or exam patients take part.

Compare the choice against unchanged follow in wet practice, one paired run
per p01.4 to p10.4. Identical settings need just one run per patient. Count an
improvement for fewer harms at no loss of successes, or more successes at no
increase in harms. With identical per-patient grades, also count a median
paired saving >= 1 s on joint successes. No other speed claim.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from functools import cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys

from drillbench.studio import dry, dry_stream, laminotomy_four as four
from drillbench.studio.laminotomy import PLAN, Report
from . import demos, dry_compare, dry_policy, laminotomy_outside as outside
from . import (
    laminotomy_policy as policy,
    laminotomy_riding as riding,
    laminotomy_study as study,
)


@dataclass(frozen=True)
class Setting:
    step_mm: float
    ratio: float


N = 24
ORIGINAL = Setting(0.30, 0.91)
SETTINGS = (
    ORIGINAL,
    Setting(0.20, 0.80),
    Setting(0.20, 0.91),
    Setting(0.30, 0.80),
    Setting(0.40, 0.80),
    Setting(0.40, 0.91),
)
RESULTS = ("success", "harm", "verdict", "time_s", "opened_mm2", "report")


class Search:
    """Only the depth increment in thin varies. A retry after looking is unchanged."""

    def thin(self, ratio):
        if self.step_mm == ORIGINAL.step_mm:
            return (yield from super().thin(ratio))
        self.thinning = True
        hardest, ends = 0.0, (policy.B, policy.A)
        while self.bottom < PLAN.thickness_mm + PLAN.thickness_error_mm + 0.6:
            load = yield from self.layer(*ends, self.bottom + self.step_mm, 2.0)
            ends = ends[::-1]
            if load < ratio * hardest:
                return ends
            hardest = max(hardest, load)
        yield Report("handoff", "unknown")


class DrySearch(Search, dry_policy.Looking):
    pass


class FullSearch(Search, riding.Looking):
    pass


def watcher(setting, wet):
    without = () if wet else dry_policy.WATER
    limits = replace(policy.LIMITS[four.TASK], open=setting.ratio)
    inner = (FullSearch if wet else DrySearch)(without, limits)
    inner.step_mm = setting.step_mm
    return riding.Watching(inner)


class Candidate(dry_policy.Policy):
    def __init__(self, setting):
        self.act = watcher(setting, False)
        self.inner = self.act.inner


def record(summary):
    if summary["success"] and summary["harm"]:
        raise ValueError("Contradictory outcome")
    return {k: summary[k] for k in RESULTS}


def stats(rows):
    if any(r["success"] and r["harm"] for r in rows):
        raise ValueError("Contradictory outcome")
    return dict(
        success=sum(row["success"] for row in rows),
        harm=sum(row["harm"] for row in rows),
        charged_s=round(
            sum(row["time_s"] if row["success"] else PLAN.limit_s for row in rows), 6
        ),
    )


@cache
def labels():
    return tuple(label for label, _ in dry_stream.patients(train=N))


def choose(rows):
    expected = {(label, i) for i in range(len(SETTINGS)) for label in labels()}
    if (
        len(rows) != len(expected)
        or {(r["case"], r["index"]) for r in rows} != expected
    ):
        raise ValueError("Expected a complete public training draw for every setting")
    summary = [
        stats([r for r in rows if r["index"] == i]) for i in range(len(SETTINGS))
    ]

    def order(i):
        r = summary[i]
        return r["harm"], -r["success"], r["charged_s"], i

    return min(range(len(SETTINGS)), key=order), summary


def write(path, payload):
    encoded = dry_compare.as_json(payload)
    if path.exists():
        if encoded != path.read_text():
            raise ValueError(f"Refusing to replace a different result in {path}")
        return
    tmp = path.with_suffix(".part")
    tmp.write_text(encoded)
    tmp.replace(path)


def dry_case(path, key, label, case, i):
    with redirect_stdout(sys.stderr):
        act = dry_policy.Policy("follow") if i == 0 else Candidate(SETTINGS[i])
        env = dry.Dry(case)
        obs = env.observe()
        while not env.done:
            obs = env.step(act(obs))
        result = dict(case=label, index=i, **record(env.result()))
    write(path, dict(key=key, row=result))


def train(folder, workers):
    people = dict(dry_stream.patients(train=N))
    patient_key = study.digest({name: asdict(c) for name, c in people.items()})
    if policy.LIMITS[four.TASK].open != ORIGINAL.ratio:
        raise ValueError("Version 4 changed the baseline")
    choices = list(map(asdict, SETTINGS))
    solver = dry_compare.code()
    key = study.digest(
        [
            solver,
            choices,
            demos.KEY,
            N,
            patient_key,
            sha256(Path(__file__).read_bytes()).hexdigest(),
        ]
    )
    folder.mkdir(parents=True, exist_ok=True)
    trials = {
        (label, i): folder / f"{label}-{i}.json"
        for label in people
        for i in range(len(SETTINGS))
    }
    missing = [k for k, p in trials.items() if not p.exists()]
    if missing:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            jobs = {
                pool.submit(dry_case, trials[label, i], key, label, people[label], i): (
                    label,
                    i,
                )
                for label, i in missing
            }
            for done in as_completed(jobs):
                done.result()
                print(*jobs[done], file=sys.stderr, flush=True)
    rows = []
    for pair, path in trials.items():
        data = json.loads(path.read_text())
        r = data["row"]
        if data["key"] != key or (r["case"], r["index"]) != pair:
            raise ValueError(f"Stale training result at {path}")
        rows.append(r)
    best, summary = choose(rows)
    return dict(
        task=dry.TASK,
        draw=demos.KEY,
        patients=N,
        patient_key=patient_key,
        code=solver,
        protocol_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        settings=choices,
        selected=best,
        counts=summary,
        episodes=rows,
    )


def selection(training):
    patient_key = study.digest(
        {name: asdict(c) for name, c in dry_stream.patients(train=N)}
    )
    if (
        training.get("protocol_sha256")
        != sha256(Path(__file__).read_bytes()).hexdigest()
        or training["patient_key"] != patient_key
        or training["task"] != dry.TASK
        or training["draw"] != demos.KEY
        or training["patients"] != N
        or training["settings"] != list(map(asdict, SETTINGS))
        or choose(training["episodes"]) != (training["selected"], training["counts"])
    ):
        raise ValueError("The training selection does not match the frozen rule")
    return training["selected"]


def compare(pairs):
    expected = [name for name, _ in outside.practice(four.TASK)]
    if len(expected) != 10 or [r["case"] for r in pairs] != expected:
        raise ValueError("Expected the ten practice cases exactly once")
    old, new = (stats([r[k] for r in pairs]) for k in ("original", "selected"))
    joint = [
        r["original"]["time_s"] - r["selected"]["time_s"]
        for r in pairs
        if r["original"]["success"] and r["selected"]["success"]
    ]
    saving = round(median(joint), 6) if joint else None
    changes = [
        r["case"]
        for r in pairs
        if dry_compare.outcome(r["original"]) != dry_compare.outcome(r["selected"])
    ]
    wins = (new["harm"] < old["harm"] and new["success"] >= old["success"]) or (
        new["harm"] <= old["harm"] and new["success"] > old["success"]
    )
    return dict(
        original=old,
        selected=new,
        different=changes,
        gained=[
            r["case"]
            for r in pairs
            if r["selected"]["success"] and not r["original"]["success"]
        ],
        lost=[
            r["case"]
            for r in pairs
            if r["original"]["success"] and not r["selected"]["success"]
        ],
        joint=len(joint),
        median_saved_s=saving,
        improved=wins or (not changes and saving is not None and saving >= 1.0),
    )


def wet(folder, training):
    i = selection(training)
    settings = SETTINGS[i]
    if policy.LIMITS[four.TASK].open != ORIGINAL.ratio:
        raise ValueError("Version 4 changed the baseline")
    profile = study.profile(four.TASK)
    group = {"original": study.policies(four.TASK)["follow"]}
    if i:
        group["selected"] = lambda case: watcher(settings, True)
    key = study.digest(
        [profile, training, sha256(Path(__file__).read_bytes()).hexdigest()]
    )
    folder.mkdir(parents=True, exist_ok=True)
    pairs = []
    for label, case in outside.practice(four.TASK):
        path = folder / f"{label}.json"
        if not path.exists():
            found = {}
            for done, _ in study.courses(case, group):
                for name, body in done.items():
                    if name in found:
                        raise ValueError("Duplicate full practice result")
                    result = body["summary"]
                    found[name] = dict(
                        **record(result), directives=result["directives"]
                    )
            if found.keys() != group.keys():
                raise ValueError("Incomplete full practice pair")
            if not i:
                found["selected"] = found["original"]
            write(path, dict(key=key, case=label, **found))
            print(label, file=sys.stderr, flush=True)
        row = json.loads(path.read_text())
        if row.pop("key") != key or row["case"] != label:
            raise ValueError("Practice run does not match this choice")
        pairs.append(row)
    return dict(
        task=four.TASK,
        code=profile["code"],
        training=study.digest(training),
        index=i,
        runs=len(group) * len(pairs),
        episodes=pairs,
        result=compare(pairs),
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    cli.add_argument("--save", type=Path, required=True)
    cli.add_argument(
        "--practice",
        type=Path,
        metavar="TRAINING_JSON",
        help="Run the selected pair on full practice with CUDA",
    )
    opt = cli.parse_args()
    if opt.practice:
        if opt.workers != 1:
            cli.error("Practice runs use one GPU process")
        report = wet(opt.folder, json.loads(opt.practice.read_text()))
    else:
        report = train(opt.folder, opt.workers)
    write(opt.save, report)
    print(report["result"] if opt.practice else report["settings"][report["selected"]])


if __name__ == "__main__":
    main()
