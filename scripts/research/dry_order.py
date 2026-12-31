"""Add the lowest dry setting to the original paired practice test.

This supplement was specified during training, before viewing scores or
starting full practice. Keep dry_transfer.py and its selection rule frozen.

python -m scripts.research.dry_order chosen.json --save benchmarks/dry-training.json
python -m scripts.research.dry_order benchmarks/dry-training.json --practice .build/dry-full --save paired.json
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

from drillbench.studio import laminotomy_four as four
from . import dry_transfer as transfer
from . import laminotomy_outside as outside
from . import laminotomy_study as study


def arms(training):
    """Unchanged winner and the last non-baseline setting in the same ordering."""
    selected = transfer.selection(training)

    def key(i):
        r = training["counts"][i]
        return r["harm"], -r["success"], r["charged_s"], i

    order = sorted(range(len(transfer.SETTINGS)), key=key)
    if order[0] != selected:
        raise ValueError("The frozen choice and ordering disagree")
    last = order[-1] if order[-1] != 0 else order[-2]
    return dict(original=0, selected=selected, last=last)


def lock(training):
    if "comparison" in training:
        raise ValueError("Already declared")
    return dict(
        training,
        comparison=dict(
            indices=arms(training),
            draw=study.digest(training),
            script=sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )


def contrast(rows):
    """Positive savings mean the chosen variant was faster than the original."""

    def versus(name):
        return transfer.compare(
            [
                dict(case=r["case"], original=r["original"], selected=r[name])
                for r in rows
            ]
        )

    best, last = versus("selected"), versus("last")
    a, b = last["original"], last["selected"]
    if a["harm"] != b["harm"]:
        worse, why = b["harm"] > a["harm"], "harm"
    elif a["success"] != b["success"]:
        worse, why = b["success"] < a["success"], "success"
    elif last["different"]:
        worse, why = None, "changed_grades"
    elif not last["joint"]:
        worse, why = None, "no_joint_success"
    elif abs(last["median_saved_s"]) < 1.0:
        worse, why = None, "within_one_second"
    else:
        worse, why = last["median_saved_s"] < 0.0, "time"
    return dict(selected=best, last=last, last_worse=worse, decided_by=why)


def run(folder, version, plan, pair):
    label, case = pair
    path = folder / f"{label}.json"
    index = plan["indices"]
    group = {"original": study.policies(four.TASK)["follow"]}
    for name in ("selected", "last"):
        if index[name]:
            group[name] = lambda _, i=index[name]: transfer.watcher(
                transfer.SETTINGS[i], True
            )
    key = study.digest([version, plan, label])
    if not path.exists():
        found = {}
        for finished, _ in study.courses(case, group):
            for name, body in finished.items():
                if name in found:
                    raise ValueError("Duplicate full practice result")
                summary = body["summary"]
                found[name] = dict(
                    **transfer.record(summary), directives=summary["directives"]
                )
        if found.keys() != group.keys():
            raise ValueError("Incomplete full practice result")
        found.setdefault("selected", found["original"])
        row = dict(case=label, **{k: found[k] for k in index})
        transfer.write(path, dict(key=key, row=row, digest=study.digest(row)))
        print(label, flush=True)
    stored = json.loads(path.read_text())
    row = stored["row"]
    if (
        stored["key"] != key
        or stored["digest"] != study.digest(row)
        or row["case"] != label
        or row.keys() != {"case", *index}
    ):
        raise ValueError("Different or changed practice result")
    return row


def practice(training, folder, workers):
    raw = dict(training)
    plan = raw.pop("comparison", None)
    if plan != lock(raw)["comparison"]:
        raise ValueError("Expected the registered training result")
    pairs = list(outside.practice(four.TASK))
    version = study.profile(four.TASK)
    folder.mkdir(parents=True, exist_ok=True)
    single = partial(run, folder, version, plan)
    if workers == 1:
        rows = list(map(single, pairs))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(single, pairs))
    return dict(
        task=four.TASK,
        code=version["code"],
        comparison=plan,
        runs=len(pairs) * len(set(plan["indices"].values())),
        episodes=rows,
        result=contrast(rows),
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("training", type=Path)
    cli.add_argument("--save", type=Path, required=True)
    cli.add_argument(
        "--practice", type=Path, help="Run the full practice cases with CUDA"
    )
    cli.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    options = cli.parse_args()
    raw = json.loads(options.training.read_text())
    if options.practice:
        result = practice(raw, options.practice, options.workers)
    else:
        result = lock(raw)
    transfer.write(options.save, result)
    print(result.get("result", result["comparison"]["indices"]))


if __name__ == "__main__":
    main()
