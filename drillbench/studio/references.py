"""Precomputed *simulation* baselines for the public tracks, with replay projects."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

from ..atlas import BASE
from .catalog import now
from .competition import (
    PROTOCOLS,
    baselines,
    baseline_spec,
    tasks,
    leaderboard,
    score_project,
)
from .core import Runtime, check, evidence
from .jobs import execute

ROOT = BASE / "assets/studio/references"


def run_one(entry):
    key, policy = entry
    spec = baseline_spec(key, policy)
    e = Runtime()
    rows = [
        execute(e, dict(slot=i, **settings)) for i, settings in enumerate(tasks(spec))
    ]
    return wrap(spec, rows, reference=True)


def wrap(spec, rows, *, reference=False):
    ts = now()
    key = evidence(
        [
            spec,
            [row.get("error") or row["project"]["paths"][0]["digest"] for row in rows],
        ]
    )
    return dict(
        spec=spec,
        id=("ref-" if reference else "run-") + key[:24],
        created=ts,
        updated=ts,
        title=spec["agent"],
        done=len(rows),
        total=len(rows),
        state="done",
        errors=sum(bool(row.get("error")) for row in rows),
        results=rows,
    )


def build(folder=ROOT, protocols=PROTOCOLS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as executor:
        for key in protocols:
            items = list(executor.map(run_one, [(key, p) for p in baselines(key)]))
            if any(s["errors"] for s in items):
                raise RuntimeError("Reference failure")
            data = dict(studies=items, checksum=evidence(items))
            file = folder / (key + ".json")
            tmp = file.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
            )
            tmp.replace(file)
            for r in leaderboard(items, key):
                print(
                    key,
                    r["rank"],
                    r["agent"],
                    r["success"],
                    r["total"],
                    r["adverse"],
                    r["abandoned"],
                    flush=True,
                )


@lru_cache(maxsize=len(PROTOCOLS))
def references(key):
    check(type(key) is str and key in PROTOCOLS)
    path = ROOT / (key + ".json")
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    check(evidence(data["studies"]) == data["checksum"])
    check(len(leaderboard(data["studies"], key)) == len(baselines(key)))
    return data["studies"]


def verify(item):
    e = Runtime()
    spec = item["spec"]
    for row, task in zip(item["results"], tasks(spec), strict=True):
        project = row["project"]
        check(project["case"] == task["case"] and project["rig"] == task["rig"])
        check(project["policy"] == task["policy"] and project["lag"] == task["lag"])
        check(score_project(e, project, task["score_rule"]) == row["score"])
    return len(item["results"])


def rankings(store, key):
    local = [
        store.study(row["id"])
        for row in store.studies()
        if row["spec"].get("protocol") == key and row["state"] == "done"
    ]
    return leaderboard([*references(key), *local], key)


if __name__ == "__main__":
    build()
