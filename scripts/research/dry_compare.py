"""Paired check against published version 4 only. No access from the practice CLI.

python -m scripts.research.dry_compare .build/dry-public --workers 4
python -m scripts.research.dry_compare .build/dry-public --audit --save out.json
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys

from drillbench.studio import dry, laminotomy_four as four
from . import dry_policy, laminotomy_study as study
from .laminotomy_policy import LIMITS

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "benchmarks" / "laminotomy-4.json"
FIELDS = (
    "verdict",
    "success",
    "harm",
    "report",
    "missed_bleed",
    "time_s",
    "through_s",
    "opened_mm2",
    "deepest_mm",
    "peak_n",
    "record",
    "caught_s",
    "blood_ml",
    "blind_cutting_s",
    "latent_bleed_ml_min",
)
CATEGORIES = "success", "harm", "other"


def as_json(x):
    return json.dumps(x, indent=2, allow_nan=False) + "\n"


def cases(public):
    original = dict(study.cases(four.TASK))
    if (
        public["task"] != four.TASK
        or len(original) != 18
        or public["profile"]["limits"] != asdict(LIMITS[four.TASK])
        or public["cases"]
        != json.loads(as_json({k: asdict(c) for k, c in original.items()}))
    ):
        raise ValueError("The published cases or thresholds differ")
    return {k: replace(c, lesion=study.DRY) for k, c in original.items()}


def code():
    """Key to the local cache. Include the compiled source, not the shared object."""
    files = study.sources("scripts.research.dry_policy")
    files["dry_native.cpp"] = (
        Path(dry.__file__).with_name("dry_native.cpp").read_bytes()
    )
    return study.digest({k: sha256(v).hexdigest() for k, v in files.items()})


def run(path, name, label, case, key, fast=True):
    # The sensor here cannot see any scored state. Log when it can name tissue
    # to help distinguish no view from a wrong report.
    with redirect_stdout(sys.stderr):
        act = dry_policy.Policy(name)
        env = dry.Dry(case, fast=fast)
        o = env.observe()
        first = None
        peak = 0.0
        while not env.done:
            if first is None and o.seen.tissue is not None:
                first = o.time_s
            peak = max(peak, o.seen.area_mm2)
            o = env.step(act(o))
        hit = env.machine.world.through
        row = dict(
            **env.result(),
            through_s=hit["time_s"] if hit else None,
            first_view_s=first,
            peak_seen_mm2=peak,
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(as_json(dict(key=key, case=label, policy=name, episode=row)))
    tmp.replace(path)


def outcome(row):
    if row["success"] and row["harm"]:
        raise ValueError("Contradictory outcome")
    return "success" if row["success"] else "harm" if row["harm"] else "other"


def differences(wet, bare):
    """Observable discrepancies. Do not attribute causal effects from end states."""
    if wet is None:
        return ["unpaired"]
    if outcome(wet) == outcome(bare) and wet["verdict"] == bare["verdict"]:
        return []
    flags = []
    if wet["missed_bleed"]:
        flags.append("missed_bleed")
    if wet["verdict"] == "tool_collision":
        flags.append("suction_collision")
    if "tissue_contact" in (wet["verdict"], bare["verdict"]):
        flags.append("contact")
    if wet["verdict"] in ("blind_handoff", "unneeded_handoff") or bare["verdict"] in (
        "blind_handoff",
        "unneeded_handoff",
    ):
        flags.append("handoff")
    if abs(wet["opened_mm2"] - bare["opened_mm2"]) > 1.0e-5:
        flags.append("different_opening")
    return flags or ["different_report"]


def pair(public, rows):
    """Pair by patient and policy, never by position or by a replacement policy."""
    actual = {(r["case"], r["policy"]): r for r in public["episodes"]}
    if len(actual) != len(public["episodes"]):
        raise ValueError("Duplicate published result")
    result = []
    for label in cases(public):
        for name in dry_policy.POLICIES:
            k = (label, name)
            b = rows[k]
            if k not in actual and name != "feel_twice":
                raise ValueError(f"No result for {k}")
            w = {f: actual[k][f] for f in FIELDS} if k in actual else None
            result.append(
                dict(
                    case=label,
                    policy=name,
                    dry=b,
                    full=w,
                    same=outcome(w) == outcome(b) if w else None,
                    differences=differences(w, b),
                )
            )
    if len(rows) != len(result):
        raise ValueError("Unexpected policy or patient")
    return result


def summary(pairs):
    result = {}
    for name in dry_policy.POLICIES:
        group = [p for p in pairs if p["policy"] == name]

        def counts(source):
            c = Counter(outcome(p[source]) for p in group if p[source] is not None)
            return [c[k] for k in CATEGORIES] if c else None

        n = sum(p["same"] is not None for p in group)
        result[name] = dict(
            dry=counts("dry"),
            full=counts("full"),
            paired=n,
            same=sum(p["same"] is True for p in group) if n else None,
        )
    return result


def cached(folder, workers, key, people, wanted, fast=True):
    """Cache checks and practice runs separately and reject mismatched data."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {(label, name): folder / f"{label}-{name}.json" for label, name in wanted}

    def load(k):
        p = paths[k]
        saved = json.loads(p.read_text())
        if saved["key"] != key or (saved["case"], saved["policy"]) != k:
            raise ValueError(f"Incompatible cached run at {p}. Choose a new directory")
        return saved["episode"]

    rows = {k: load(k) for k, path in paths.items() if path.is_file()}
    missing = [k for k in paths if k not in rows]
    if missing:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            jobs = {
                pool.submit(
                    run, paths[label, name], name, label, people[label], key, fast
                ): (
                    label,
                    name,
                )
                for label, name in missing
            }
            for done in as_completed(jobs):
                done.result()
                print(*jobs[done], file=sys.stderr, flush=True)
    rows.update({k: load(k) for k in missing})
    return rows


def study_pairs(folder, workers, *, audit=False):
    data = PUBLIC.read_bytes()
    public = json.loads(data)
    people = cases(public)
    source = code()
    key = study.digest([sha256(data).hexdigest(), source])
    wanted = [(label, name) for label in people for name in dry_policy.POLICIES]
    table = pair(public, cached(folder, workers, key, people, wanted))
    if audit:
        # Check whether the original contact solve changes any discrepancy.
        check = [
            (p["case"], p["policy"]) for p in table if p["full"] and p["differences"]
        ]
        again = cached(
            folder / "reference",
            workers,
            study.digest([key, "reference"]),
            people,
            check,
            False,
        )
        for p in table:
            k = p["case"], p["policy"]
            if k in again:
                p["reference_dry"] = again[k]
    return dict(
        task=dry.TASK,
        reference=four.TASK,
        reference_sha256=sha256(data).hexdigest(),
        code=source,
        limits=public["profile"]["limits"],
        order=CATEGORIES,
        counts=summary(table),
        episodes=table,
    )


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args.add_argument("--save", type=Path)
    args.add_argument(
        "--audit",
        action="store_true",
        help="Repeat discrepancies with the original arm solver",
    )
    opt = args.parse_args()
    report = study_pairs(opt.folder, opt.workers, audit=opt.audit)
    if opt.save:
        opt.save.write_text(as_json(report))
    print(as_json(report["counts"]), end="")


if __name__ == "__main__":
    main()
