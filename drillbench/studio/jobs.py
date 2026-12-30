"""Bounded background evaluation. Each run stays attributable to a CT and configuration."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
import multiprocessing
import statistics
import time
import traceback

from ..navigation import CASES, DEVELOPMENT
from .catalog import Catalog
from .cases import case_ids, is_local
from .core import Runtime, check
from .rig import Rig, PROGRAMS, inspect_rig


def validate_spec(spec, *, workspace=None):
    if isinstance(spec, dict) and "protocol" in spec:
        from .competition import validate_entry

        return validate_entry(spec)
    check(
        isinstance(spec, dict) and spec.keys() == {"cases", "policies", "lags", "rigs"}
    )
    for name, options, kind in (
        ("cases", CASES + case_ids(workspace), str),
        ("policies", PROGRAMS, str),
        ("lags", (0, 1), int),
    ):
        values = spec[name]
        check(isinstance(values, list) and 1 <= len(values) <= min(32, len(options)))
        check(
            all(type(i) is kind and i in options for i in values)
            and len(set(values)) == len(values)
        )
    check(isinstance(spec["rigs"], list) and 1 <= len(spec["rigs"]) <= 2)
    rigs = [Rig.from_json(d) for d in spec["rigs"]]
    check(len(set(rigs)) == len(rigs))
    return dict(spec, rigs=[r.data() for r in rigs])


def schedule(spec):
    if "protocol" in spec:
        from .competition import tasks

        return tasks(spec)
    return [
        dict(
            case=c,
            policy=p,
            lag=delay,
            rig=spec["rigs"][i],
            variant="AB"[i],
            split="local"
            if is_local(c)
            else ("development" if c in DEVELOPMENT else "evaluation"),
        )
        for c, p, delay, i in product(
            spec["cases"], spec["policies"], spec["lags"], range(len(spec["rigs"]))
        )
    ]


def execute(engine, task):
    began = time.perf_counter()
    result = {k: task[k] for k in ("case", "policy", "lag", "variant", "split", "slot")}
    if "trial" in task:
        result["trial"] = task["trial"]
    rig = Rig.from_json(task["rig"])
    try:
        proof = inspect_rig(engine.lab, task["case"], rig)
        if proof["status"] != "ok":
            result["error"] = proof["reason"]
        else:
            p = engine.open(
                task["case"],
                task["policy"],
                task["lag"],
                rig=rig,
                tape=task.get("tape"),
            )
            from .competition import score_project

            result.update(
                project=p,
                score=score_project(engine, p, task.get("score_rule", "clean-goal/1")),
                error=None,
            )
    except Exception:
        # Record a failed run without dropping the denominator or including local paths.
        traceback.print_exc()
        result["error"] = "integration"
    result["elapsed_ms"] = round((time.perf_counter() - began) * 1000, 2)
    return result


def groups(study):
    groups = defaultdict(list)
    for row in study["results"]:
        groups[row["split"], row["policy"], row["lag"], row["variant"]].append(row)
    output = []
    for (split, policy, lag, variant), results in groups.items():
        ok = [r["score"] for r in results if not r.get("error")]

        def count(key):
            return sum(bool(r[key]) for r in ok)

        output.append(
            dict(
                split=split,
                policy=policy,
                lag=lag,
                variant=variant,
                total=len(results),
                unique_cases=len({r["case"] for r in results}),
                valid=len(ok),
                errors=len(results) - len(ok),
                complete=count("complete"),
                qualified=sum(m.get("qualified", m["complete"]) for m in ok),
                crossings=sum(m.get("min_tool_clearance_mm", 0) < 0 for m in ok),
                spill=count("spill"),
                protected=count("peak_protected"),
                probe=count("probe_contact"),
                drill=count("drill_contact"),
                alarm=count("alarm"),
                blocked=count("blocked"),
                mean_coverage=statistics.fmean(r["coverage"] for r in ok)
                if ok
                else None,
                worst_force=max((r["peak_n"] for r in ok), default=None),
                worst_spill=max((r["spill"] for r in ok), default=None),
            )
        )
    return output


def _worker(path, wake, stop):
    store = Catalog(path)
    engine = Runtime(store.path.parent)
    while not stop.is_set():
        wake.clear()
        task = store.claim()
        if task is None:
            wake.wait(5.0)
            continue
        result = execute(engine, task)
        store.finish(task, result)


class Worker:
    """Only the owner process may start or recover the evaluator."""

    def __init__(self, store):
        self.store = store
        self.proc = None

    @property
    def alive(self):
        return self.proc is not None and self.proc.is_alive()

    def start(self):
        if self.alive:
            self.wake.set()
            return
        self.store.recover()
        ctx = multiprocessing.get_context("spawn")
        self.stop = ctx.Event()
        self.wake = ctx.Event()
        self.proc = ctx.Process(
            target=_worker, args=(self.store.path, self.wake, self.stop), daemon=True
        )
        self.proc.start()

    def close(self):
        if self.alive:
            self.stop.set()
            self.wake.set()
            self.proc.join(15)
            if self.alive:
                self.proc.terminate()
                self.proc.join(5)
        self.store.recover()
