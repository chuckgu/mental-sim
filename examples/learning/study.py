"""Train three ACT policies, select on practice, then run one held-out comparison.

Use a new output directory for each preregistered study. Finished practice trials
are reusable. Once held-out play starts this driver never automatically retries it.
"""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from examples.research.laminotomy import connect

from . import act, features as f, records
from .env import STUDIO


SIZES = (25, 50, 100)
RULES = ("touch", "clear", "look", "draw", "dura", "release")
PRACTICE = {f"p{i:02d}.2" for i in range(1, 11)}
BASELINE = STUDIO.parent / "benchmarks" / "laminotomy-2.json"


def label(n):
    return f"act-{n:03d}"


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


def choose(entrants):
    if set(entrants) != set(SIZES) or not all(
        matched(rows, label(n), PRACTICE) for n, rows in entrants.items()
    ):
        raise ValueError("Expected each policy on the same ten practice patients")
    reports = {label(n): summary(rows) for n, rows in entrants.items()}

    def order(n):
        s = reports[label(n)]
        return s["harm"] - s["success"], s["harm"], n

    return dict(selected=min(SIZES, key=order), practice=reports)


def paired(entrants):
    """Broken (1) and kept (0) in size order, on common practice exposures only."""
    index = {n: {r["case"]: r["directives"] for r in entrants[n]} for n in SIZES}
    counts = {}
    for rule in RULES:
        patterns = Counter()
        for case in sorted(PRACTICE):
            group = [index[n][case][rule] for n in SIZES]
            if all(g["applied"] for g in group):
                patterns["".join("1" if g["broken"] else "0" for g in group)] += 1
        counts[rule] = dict(common=patterns.total(), broken_pattern=dict(patterns))
    return counts


def check_conditions(reference, result):
    if any(reference[k] != result[k] for k in ("task", "plan", "cases")):
        raise ValueError("Cases, plan or task differ from the published reference")


def comparison(rows, selected):
    # This file is read only after selection. Reuse the published reference runs.
    base = json.loads(BASELINE.read_text())
    cases = set(base["cases"])
    groups = {
        k: [x for x in base["episodes"] if x["policy"] == k]
        for k in ("careful", "force")
    }
    groups[label(selected)] = rows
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
    name = label(ticket["selected"])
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


def test_policy(folder, n, device, practice):
    name = label(n)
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


def plan(data, device, steps, batch):
    proof = json.loads((data / "verification.json").read_text())
    if (
        proof["key"] != "drillbench-train/1"
        or proof["policy"] != "careful"
        or proof["task"] != f.TASK
        or proof["verification"]["episodes"] != max(SIZES)
        or len(proof["episodes"]) != max(SIZES)
        or any(
            proof["verification"][key]
            for key in ("state_max_error", "action_max_error", "rgb_max_error")
        )
    ):
        raise ValueError("Expected the verified 100-episode careful training draw")
    files = (
        "act.py",
        "features.py",
        "env.py",
        "study.py",
        "requirements.txt",
        "convert.py",
        "records.py",
    )
    training_code = {k: records.hash_file(Path(__file__).with_name(k)) for k in files}
    return dict(
        task=f.TASK,
        seed=act.SEED,
        sizes=list(SIZES),
        n_obs_steps=1,
        n_action_steps=1,
        pairing="Same practice case and instruction applied at all sizes. 1 means broken.",
        device=device,
        steps=steps,
        batch=batch,
        verified_sha256=records.hash_file(data / "verification.json"),
        program=training_code,
        selection="max(success - harm), min(harm), min(demos)",
    )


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


def run(data, folder, device, steps, batch, through):
    config = plan(data, device, steps, batch)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "protocol.json").exists() and any(folder.iterdir()):
        raise ValueError("Start a study in a fresh directory")
    fixed(folder / "protocol.json", config)
    for n in SIZES:
        checkpoint = folder / label(n)
        if not checkpoint.exists():
            act.fit(data, checkpoint, n, device=device, steps=steps, batch_size=batch)
        hashes = fingerprint(checkpoint)
        fixed(folder / (label(n) + ".checkpoint.json"), hashes)
    if through == "train":
        return
    entrants = {}
    for n in SIZES:
        report = folder / f"{label(n)}.practice-2.json"
        if not report.exists():
            test_policy(folder, n, device, True)
        entrants[n] = json.loads(report.read_text())["episodes"]
    selection = choose(entrants)
    n = selection["selected"]
    ticket = dict(
        selection,
        checkpoint=fingerprint(folder / label(n)),
        protocol_sha256=records.hash_file(folder / "protocol.json"),
    )
    fixed(folder / "selection.json", ticket)
    print(f"Practice. Selected {label(n)}", flush=True)
    show(ticket["practice"])
    if through == "practice":
        review(folder, True)
        return
    result = once(folder, ticket, lambda: test_policy(folder, n, device, False))
    reference = json.loads(BASELINE.read_text())
    check_conditions(reference, result)
    groups = comparison(result["episodes"], n)
    print("Held-out results. Reference rows are from the published /2 table.")
    show(groups)
    final = dict(
        selected=n,
        practice=ticket["practice"],
        evaluation=groups,
        paired_practice=paired(entrants),
        training={
            label(k): json.loads((folder / label(k) / "training.json").read_text())
            for k in SIZES
        },
        reference_sha256=records.hash_file(BASELINE),
        reference_profile=reference["profile"],
        profile=result["profile"],
    )
    fixed(folder / "comparison.json", final)
    review(folder, False)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=act.STEPS)
    p.add_argument("--batch-size", type=int, default=act.BATCH)
    p.add_argument(
        "--through", choices=("train", "practice", "evaluation"), default="evaluation"
    )
    args = p.parse_args()
    run(
        args.dataset,
        args.folder,
        args.device,
        args.steps,
        args.batch_size,
        args.through,
    )


if __name__ == "__main__":
    main()
