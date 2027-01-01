"""Train one ACT policy before choosing the budget for a paired comparison.

Use a new output directory for each preregistered study. Finished practice trials
are reusable. Once held-out play starts this driver never automatically retries it.
"""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory
import subprocess

from examples.research.laminotomy import connect

from . import (
    act,
    batches,
    convert,
    countdown,
    curves,
    features as f,
    records,
    validation,
)
from .env import STUDIO


SIZES = (25, 50, 100)
PILOT = (100, True)


def models(sizes):
    return tuple((n, past) for n in sizes for past in (False, True))


MODELS = models(SIZES)
RULES = ("touch", "clear", "look", "draw", "dura", "release")
PRACTICE = {f"p{i:02d}.2" for i in range(1, 11)}
BASELINE = STUDIO.parent / "benchmarks" / "laminotomy-2.json"


def label(n, past=False):
    return f"act-history-{n:03d}" if past else f"act-{n:03d}"


def summary(rows):
    good = sum(x["success"] for x in rows)
    bad = sum(x["harm"] for x in rows)
    rules = {
        k: dict(
            applied=sum(r["directives"][k]["applied"] for r in rows),
            broken=sum(r["directives"][k]["broken"] for r in rows),
        )
        for k in RULES
    }
    return dict(
        success=good,
        harm=bad,
        other=len(rows) - good - bad,
        median_s=median(r["time_s"] for r in rows),
        timeouts=sum(r["verdict"] == "timeout" for r in rows),
        rules=rules,
    )


def matched(rows, name, cases):
    return (
        len(rows) == len(cases)
        and {r["case"] for r in rows} == cases
        and all(r["policy"] == name for r in rows)
    )


def choose(entrants, keys=SIZES):
    """Order by net success, then harm, cohort size, then current-only inputs."""
    if set(entrants) != set(keys):
        raise ValueError("Incomplete set of practice runs")
    reports = {}
    for k in keys:
        name = label(*k) if isinstance(k, tuple) else label(k)
        rows = entrants[k]
        if not matched(rows, name, PRACTICE):
            raise ValueError("Expected each policy on the same ten practice patients")
        reports[name] = summary(rows)

    def order(k):
        name = label(*k) if isinstance(k, tuple) else label(k)
        s = reports[name]
        return s["harm"] - s["success"], s["harm"], k

    return dict(selected=min(keys, key=order), practice=reports)


def paired(entrants, keys=SIZES):
    """Broken (1) and kept (0) in the specified order on common exposures."""
    index = {k: {r["case"]: r["directives"] for r in entrants[k]} for k in keys}
    counts = {}
    for rule in RULES:
        patterns = Counter()
        for case in sorted(PRACTICE):
            group = [index[k][case][rule] for k in keys]
            if all(g["applied"] for g in group):
                patterns["".join("1" if g["broken"] else "0" for g in group)] += 1
        counts[rule] = dict(common=patterns.total(), broken_pattern=dict(patterns))
    return counts


def select(entrants, sizes=SIZES):
    ranking = choose(entrants, models(sizes))
    selected, past = ranking.pop("selected")
    contrast = ((25, True), (100, False))
    a, b = (ranking["practice"][label(*k)] for k in contrast)
    return dict(
        ranking,
        selected=selected,
        history=past,
        paired={str(n): paired(entrants, [(n, False), (n, True)]) for n in sizes},
        by_size={
            name: paired(entrants, [(n, flag) for n in sizes])
            for name, flag in (("current", False), ("history", True))
        },
        contrast=dict(
            order=[label(*k) for k in contrast],
            net_difference=(a["success"] - a["harm"]) - (b["success"] - b["harm"]),
            rules=paired(entrants, contrast),
        ),
    )


def check_conditions(reference, result):
    if any(reference[k] != result[k] for k in ("task", "plan", "cases")):
        raise ValueError("Cases, plan or task differ from the published reference")


def comparison(rows, selected, past=False):
    # This file is read only after selection. Reuse the published reference runs.
    base = json.loads(BASELINE.read_text())
    cases = set(base["cases"])
    groups = {
        k: [x for x in base["episodes"] if x["policy"] == k]
        for k in ("careful", "force")
    }
    groups[label(selected, past)] = rows
    if not all(matched(r, name, cases) for name, r in groups.items()):
        raise ValueError("Expected each evaluation patient once per policy")
    return {name: summary(r) for name, r in groups.items()}


def fixed(path, value):
    """The first writer fixes this file, including across interrupted launches."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Previously fixed {path.name} differs")
    else:
        with path.open("x") as handle:
            handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def once(folder, ticket, play):
    name = label(ticket["selected"], ticket.get("history", False))
    table = folder / f"{name}.evaluation-2.json"
    choice = folder / "selection.json"
    mark = folder / "evaluation-started.json"
    if mark.exists() and not choice.is_file():
        raise ValueError("Missing selection for a started evaluation")
    fixed(choice, ticket)
    digest = records.hash_file(choice)
    if mark.exists():
        if json.loads(mark.read_text())["selection_sha256"] != digest:
            raise ValueError("The evaluation was started with a different selection")
        if not table.is_file():
            raise RuntimeError(
                "Held-out play already started. Inspect partial records before proceeding."
            )
    else:
        if table.exists() or any(folder.glob("c*.*-act-*.json")):
            raise ValueError(
                "Evaluation folder must contain no previous evaluation trials"
            )
        # Exclusive creation also prevents two simultaneous submissions.
        with mark.open("x") as fh:
            json.dump(dict(selection_sha256=digest), fh)
        play()
    return json.loads(table.read_text())


def fingerprint(folder):
    names = ("model.safetensors", "config.json", "normalization.json", "training.json")
    return {name: records.hash_file(folder / name) for name in names}


def test_policy(folder, n, device, practice, past=False):
    name = label(n, past)
    actor = act.TeacherClone(folder / name, device)

    def start(hello):
        if hello["task"] != f.TASK:
            raise ValueError("Unexpected task")
        actor.reset()
        return actor

    cmd = [
        str(STUDIO),
        "laminotomy",
        "--task",
        f.TASK,
        "--agent",
        name,
        "--folder",
        str(folder),
    ]
    if practice:
        cmd.append("--practice")
    return connect(cmd, start)


def verify_draw(path, key, prefix, count):
    proof = json.loads((path / "verification.json").read_text())
    if (
        proof["key"] != key
        or proof["policy"] != "careful"
        or proof["task"] != f.TASK
        or proof["labels"] != [f"{prefix}{i + 1:02d}.2" for i in range(count)]
        or proof["verification"]["episodes"] != count
        or len(proof["episodes"]) != count
        or len(set(proof["episodes"])) != count
        or any(
            proof["verification"][k]
            for k in ("state_max_error", "action_max_error", "rgb_max_error")
        )
    ):
        raise ValueError(f"Expected the verified {count}-episode {prefix} draw")
    return set(proof["episodes"])


def plan(data, device, *, timed=False):
    practice = convert.practice_path(data)
    train = verify_draw(data, "drillbench-train/1", "d", max(SIZES))
    held = verify_draw(practice, records.PRACTICE, "p", len(PRACTICE))
    if train & held:
        raise ValueError("One or more practice episodes appear in the training data")
    files = (
        "act.py",
        "features.py",
        "env.py",
        "study.py",
        "requirements.txt",
        "convert.py",
        "records.py",
        "history.py",
        "validation.py",
        "batches.py",
        "curves.py",
        "countdown.py",
    )
    return dict(
        report_target=(
            dict(
                cap_s=countdown.CAP_S,
                below_s=countdown.REPORT_S,
                content="final ten seconds inclusive",
                scope="pilot only",
            )
            if timed
            else "sparse"
        ),
        task=f.TASK,
        seed=act.SEED,
        sizes=list(SIZES),
        history=[False, True],
        n_obs_steps=1,
        n_action_steps=1,
        batch=act.BATCH,
        device=device,
        sampling="Seven motion starts and one report start per update, with replacement",
        verification=[
            records.hash_file(path / "verification.json") for path in (data, practice)
        ],
        program={k: records.hash_file(Path(__file__).with_name(k)) for k in files},
        validation=dict(
            every=validation.INTERVAL,
            max=validation.MAX_UPDATES,
            short=validation.SHORT_UPDATES,
            tolerance=validation.TOLERANCE,
            first=label(*PILOT),
            precision="Original FP32 training, no autocast",
            choose="Gate the best pilot through 40k. If the 20k score is within 5% of the minimum, use only the first 20k for all six. Otherwise omit both 50s and use 40k for all four.",
            patients=validation.PATIENTS,
            gate=validation.MIN_TIMELY,
            criterion="First report in time, independent of its contents",
            seconds=validation.HORIZON / 10,
            score="0.5 * (mean motion error + fraction without a timely exact first report)",
            keep="earliest exact minimum",
        ),
        selection="max(success - harm), min(harm), min(demos), prefer current on a tie",
        contrast="Net successes with history at 25 minus current at 100",
        pairing="Common applied cases only. 1 means broken. Order current, history or 25, 50, 100.",
    )


def selected_check(result, n, past, updates):
    """Replay every check, including the earliest-minimum tie rule."""
    rule = validation.Selection(limit=updates)
    for row in result["checks"]:
        stats = validation.metrics(row["trials"])
        if len(row["trials"]) != len(PRACTICE) or any(
            row[k] != v for k, v in stats.items()
        ):
            raise ValueError("Inconsistent practice metrics")
        if rule.observe(row["step"], stats["score"]):
            best = row
    if (
        not rule.stop
        or (result["episodes"], result["history"]) != (n, past)
        or (result["steps"], result["best_step"]) != (updates, rule.best_step)
    ):
        raise ValueError(f"Incomplete or incorrect selection for {label(n, past)}")
    return best


def schedule(pilot):
    winner = selected_check(pilot, *PILOT, validation.MAX_UPDATES)
    second = next(
        row for row in pilot["checks"] if row["step"] == validation.SHORT_UPDATES
    )
    passed = validation.passes(winner)
    updates = validation.budget(second["score"], winner["score"]) if passed else None
    sizes = (
        list(SIZES if updates == validation.SHORT_UPDATES else (25, 100))
        if passed
        else []
    )
    return dict(
        first=label(*PILOT),
        passed=passed,
        best_step=winner["step"],
        timely=winner["timely"],
        minimum=winner["score"],
        score_20k=second["score"],
        updates=updates,
        sizes=sizes,
    )


def prefix(pilot, short):
    selected_check(short, *PILOT, validation.SHORT_UPDATES)
    if short["checks"] != pilot["checks"][: len(short["checks"])]:
        raise ValueError("Pilot prefix changed")


def fit_all(data, folder, device, *, pilot_only=False, timed=False):
    """Prove timing first. Run the history-100 pilot exactly once across both budgets."""
    if timed and not pilot_only:
        raise ValueError(
            "Time-to-report experiment is restricted to the history-100 pilot"
        )
    with TemporaryDirectory(dir=folder) as tmp:
        train = practice = None

        def fit(n, past, dst, steps, *, keep_short=False):
            nonlocal train, practice
            seal = dst.with_suffix(".checkpoint.json")
            if not dst.exists():
                if seal.exists() or (keep_short and (folder / "pilot.json").exists()):
                    raise FileNotFoundError(f"Missing fixed checkpoint {dst.name}")
                if train is None:
                    train = batches.Frames(data, cache=Path(tmp) / "train.npy")
                    practice = batches.Frames(
                        convert.practice_path(data), cache=Path(tmp) / "practice.npy"
                    )
                act.fit(
                    train,
                    dst,
                    n,
                    steps=steps,
                    device=device,
                    past=past,
                    practice=practice,
                    keep_short=keep_short,
                    timed=timed,
                )
            fixed(seal, fingerprint(dst))
            return json.loads((dst / "training.json").read_text())

        path = folder / "pilot"
        pilot = fit(*PILOT, path, validation.MAX_UPDATES, keep_short=True)
        decision = schedule(pilot)
        short = path / "short"
        prefix(pilot, json.loads((short / "training.json").read_text()))
        fixed(
            folder / "pilot.json",
            dict(decision, full=fingerprint(path), short=fingerprint(short)),
        )
        curves.write(path, {decision["first"]: pilot})
        print("History-100 pilot", decision, flush=True)
        if not decision["passed"] or pilot_only:
            return pilot, {}

        steps = decision["updates"]
        origin = short if steps == validation.SHORT_UPDATES else path
        # A separate directory keeps the ordinary inference path identical for
        # every entrant. Never select a pilot weight trained beyond this budget.
        target = folder / decision["first"]
        hashes = fingerprint(origin)
        if not target.exists():
            planned = Path(tmp) / "selected"
            planned.mkdir()
            for name in hashes:
                copyfile(origin / name, planned / name)
            planned.rename(target)
        if fingerprint(target) != hashes:
            raise ValueError("Pilot weights differ from the selected budget")
        reports = {}
        for n, past in models(decision["sizes"]):
            name = label(n, past)
            reports[name] = fit(n, past, folder / name, steps)
        return pilot, reports


def audit(pilot, reports):
    """The full pilot gates compute. Only equal-budget checks enter the comparison."""
    design = schedule(pilot)
    critical = design["first"]
    keys = models(design["sizes"])
    if set(reports) != {label(*k) for k in keys}:
        raise ValueError("Incomplete ACT comparison")
    if not design["passed"]:
        best = {critical: selected_check(pilot, *PILOT, validation.MAX_UPDATES)}
    else:
        if design["updates"] == validation.SHORT_UPDATES:
            prefix(pilot, reports[critical])
        elif reports[critical] != pilot:
            raise ValueError("Expected the original pilot")
        best = {
            label(*k): selected_check(reports[label(*k)], *k, design["updates"])
            for k in keys
        }
    return dict(best=best, gate=critical, passed=design["passed"], pilot=design)


def show_reports(check):
    print(
        "Policy | update | timely | contents correct | both | before teacher | max lead s | >2 s early | missing | short if early | motion error"
    )
    for name, row in check["best"].items():
        lead = row["max_lead_s"]
        print(
            " | ".join(
                map(
                    str,
                    (
                        name,
                        row["step"],
                        row["timely"],
                        row["content_correct"],
                        row["matched"],
                        row["before"],
                        "-" if lead is None else f"{lead:.1f}",
                        row["early"],
                        row["missing"],
                        row["short_if_early"],
                        f"{row['motion_error']:.5g}",
                    ),
                )
            ),
            flush=True,
        )


def release_timing(rows, check):
    """Compare an offline lead with the same case's actual closed-loop violation.

    Motion can diverge before reporting. Only Studio judges the observation time
    after the last cut. Handoffs and unfinished episodes do not count as passes.
    """
    bins = {
        name: dict(cases=0, applied=0, broken=0)
        for name in ("on_time", "within_early", "too_early", "unpaired")
    }
    trials = {}
    recorded = dict(zip(sorted(PRACTICE), check["trials"], strict=True))
    for row in rows:
        case = row["case"]
        r = recorded[case]
        delta = r["delta_s"]
        if delta is None:
            key = "unpaired"
        elif delta >= 0:
            key = "on_time"
        else:
            key = "within_early" if r["timely"] else "too_early"
        actual = row["directives"]["release"]
        bins[key]["cases"] += 1
        bins[key]["applied"] += int(actual["applied"])
        bins[key]["broken"] += int(actual["broken"])
        trials[case] = dict(
            recorded_delta_s=delta,
            teacher_shut_s=r["teacher_shut_s"],
            shut_at_first_s=r["shut_at_first_s"],
            short_if_early=r["short_if_early"],
            observed_s=actual.get("value"),
            applied=actual["applied"],
            broken=actual["broken"],
        )
    return dict(bins, trials=trials)


def show(groups):
    print("Policy | success | harm | other | timeout | median s | " + " | ".join(RULES))
    print("Each rule shows broken/applied. 0/0 means the rule never applied.")
    for name, s in groups.items():
        rates = [f"{s['rules'][k]['broken']}/{s['rules'][k]['applied']}" for k in RULES]
        print(
            " | ".join(
                map(
                    str,
                    [
                        name,
                        s["success"],
                        s["harm"],
                        s["other"],
                        s["timeouts"],
                        s["median_s"],
                        *rates,
                    ],
                )
            )
        )


def review(folder, practice):
    """Ask Studio for the same timestamps as /evaluation, after the actors exit."""
    root = STUDIO.parent
    choices = [root / name / "bin/python" for name in (".studio-env", ".venv")]
    python = next(
        (p for p in choices if p.is_file()), os.getenv("STUDIO_PYTHON", "python3.12")
    )
    cmd = [python, "-m", "scripts.research.lesson_review", folder.resolve()]
    if practice:
        cmd.append("--practice")
    subprocess.run(
        cmd,
        check=True,
        cwd=root,
        env=dict(
            os.environ,
            PYTHONPATH=str(root),
            PYTHONNOUSERSITE="1",
            CUDA_VISIBLE_DEVICES="",
        ),
    )
    print(f"Replay: ./studio serve --evaluation {folder}")


def run(data, folder, device, through, *, timed=False):
    if timed and through != "pilot":
        raise ValueError("Use --through pilot with --countdown. No simulator trials.")
    config = plan(data, device, timed=timed)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "protocol.json").exists() and any(folder.iterdir()):
        raise ValueError("Start a study in a fresh directory")
    fixed(folder / "protocol.json", config)
    pilot, training = fit_all(
        data, folder, device, pilot_only=through == "pilot", timed=timed
    )
    if through == "pilot" and schedule(pilot)["passed"]:
        show_reports(
            dict(
                best={
                    label(*PILOT): selected_check(pilot, *PILOT, validation.MAX_UPDATES)
                }
            )
        )
        return True
    check = audit(pilot, training)
    fixed(folder / "validation.json", check)
    curves.write(folder, training or {check["gate"]: pilot})
    show_reports(check)
    if not check["passed"]:
        print(
            "History-100 pilot failed the first-report timing check. No other models or simulator runs started.",
            flush=True,
        )
        return False
    if through == "train":
        return True
    entrants = {}
    sizes = check["pilot"]["sizes"]
    for n, past in models(sizes):
        report = folder / f"{label(n, past)}.practice-2.json"
        if not report.exists():
            test_policy(folder, n, device, True, past)
        entrants[n, past] = json.loads(report.read_text())["episodes"]
    selection = select(entrants, sizes)
    selection["release_timing"] = {
        label(*k): release_timing(rows, check["best"][label(*k)])
        for k, rows in entrants.items()
    }
    n, past = selection["selected"], selection["history"]
    ticket = dict(
        selection,
        checkpoint=fingerprint(folder / label(n, past)),
        pilot_sha256=records.hash_file(folder / "pilot.json"),
        protocol_sha256=records.hash_file(folder / "protocol.json"),
        validation_sha256=records.hash_file(folder / "validation.json"),
    )
    fixed(folder / "selection.json", ticket)
    print(f"Practice. Selected {label(n, past)}", flush=True)
    show(ticket["practice"])
    if through == "practice":
        review(folder, True)
        return True
    result = once(folder, ticket, lambda: test_policy(folder, n, device, False, past))
    reference = json.loads(BASELINE.read_text())
    check_conditions(reference, result)
    groups = comparison(result["episodes"], n, past)
    print("Held-out results. Reference rows are from the published /2 table.")
    show(groups)
    final = dict(
        ticket,
        evaluation=groups,
        training=training,
        reference_sha256=records.hash_file(BASELINE),
        reference_profile=reference["profile"],
        profile=result["profile"],
    )
    fixed(folder / "comparison.json", final)
    review(folder, False)
    return True


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--through",
        choices=("pilot", "train", "practice", "evaluation"),
        default="evaluation",
    )
    p.add_argument(
        "--countdown",
        action="store_true",
        help="Only the history-100 pilot, using time to first report",
    )
    args = p.parse_args()
    if args.countdown and args.through != "pilot":
        p.error("--countdown requires --through pilot")
    if not run(
        args.dataset, args.folder, args.device, args.through, timed=args.countdown
    ):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
