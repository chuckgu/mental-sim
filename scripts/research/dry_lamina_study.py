"""Do estimates of occluded area cause less harm than trusting visible area?

Compare the four stopping rules for wary and peek on seven development CTs.
Each CT counts once, averaging its two sides, the two practice conditions
and both lens ends. Minimize harm, then maximize success, then minimize time
(including failures). Exact ties use the published order in dry_opening.RULES.
Keep one choice per motion. On the four held-out CTs compare that choice
with visible area and the one-view estimate, deduplicating identical rules.
Follow and tilted at the tail are shared reference motions in both splits.

p01.4 has ligament, 0.5 mm breathing, 7 N/mm support and a continuous
marker. p02.4 has dura, 1.3 mm breathing, 4 N/mm support and marker loss.
The paired comparison cannot separate these factors. Only the CTs are held out.

python -m scripts.research.dry_lamina_study development .build/ct-dev --workers 4
python -m scripts.research.dry_lamina_study evaluation .build/ct-test --workers 4
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import sys

from drillbench.studio import dry_lamina as ct, dry_stream
from . import (
    dry_opening,
    dry_pairs,
    laminotomy_laminae as shapes,
    laminotomy_study as study,
)
from .dry_compare import as_json

CASES = ("p01.4", "p02.4")
CHECKING = ("wary", "peek")
ARMS = (
    ("follow", "tail"),
    ("tilted", "tail"),
    *((p, lens) for p in CHECKING for lens in ct.LENSES),
)
SITES = {"development": 14, "evaluation": 8}
FORMAT = "drillbench.dry-lamina/1"
CHOSEN = ct.ROOT / "benchmarks" / "dry-lamina-choice.json"


def specimens(split):
    with chdir(ct.ROOT):
        sites = shapes.places(split)
    if len({s.site for s in sites}) != len(sites) or len(sites) != SITES[split]:
        raise ValueError("Expected one pair of sites per L4")
    cases = dry_stream.patients(labels=list(CASES))
    for site in sites:
        for label, patient in cases:
            yield (
                (site.site, label),
                ct.Specimen(patient, site, ct.read_ct(site, "practice/" + label)),
            )


def rules(split, choice=None):
    if split == "development" and choice is None:
        return {m: dry_opening.RULES for m in CHECKING}
    if (
        split != "evaluation"
        or not choice
        or set(choice) != set(CHECKING)
        or any(x not in dry_opening.RULES for x in choice.values())
    ):
        raise ValueError("Lock exactly one rule per policy on development CTs first")
    return {
        m: tuple(dict.fromkeys(("visible", "estimate", choice[m]))) for m in CHECKING
    }


def profile():
    sources = study.sources("scripts.research.dry_lamina_study")
    sources["native"] = (ct.ROOT / "drillbench/studio/dry_native.cpp").read_bytes()
    return study.digest({k: sha256(v).hexdigest() for k, v in sources.items()})


def trial(path, digest, stamp, specimen, choices):
    _, label, policy, lens = stamp
    with redirect_stdout(sys.stderr):
        trials = dry_pairs.paired(specimen, policy, lens, choices)
    rows = []
    for rule in choices:
        row = trials[rule]
        for field in ("source", "license", "task", "ct", "actual"):
            del row[field]
        rows.append(dict(case=label, policy=policy, rule=rule, **row))
    tmp = path.with_suffix(".part")
    tmp.write_text(as_json(dict(key=digest, rows=rows)))
    tmp.replace(path)


def paired_people(rows, split, choices):
    """Count a person once. The two sides never get separate votes."""
    positions = {r["lamina"] for r in rows}
    people = sorted({s.split("-")[0] for s in positions})
    expected = {f"{person}-L4-{side}" for person in people for side in ("L", "R")}
    if len(positions) != SITES[split] or positions != expected:
        raise ValueError("Expected all pairs of sides from this split")
    needed = {
        (s, c, m, eye, r)
        for s in positions
        for c in CASES
        for m, eye in ARMS
        for r in choices.get(m, (None,))
    }
    for row in rows:
        k = tuple(row[f] for f in ("lamina", "case", "policy", "lens", "rule"))
        if k not in needed or (row["harm"] and row["success"]):
            raise ValueError("Unexpected trial or duplicate")
        needed.remove(k)
    if needed:
        raise ValueError("Unpaired trials")
    return people


def summary(rows, split, choices):
    people = paired_people(rows, split, choices)
    results = []
    for name in ("follow", "tilted", *CHECKING):
        for rule in choices.get(name, (None,)):
            same = [r for r in rows if r["policy"] == name and r["rule"] == rule]
            data = {}
            for person in people:
                part = [r for r in same if r["lamina"].startswith(person + "-")]
                data[person] = dict(
                    n=len(part),
                    harm=sum(r["harm"] for r in part),
                    success=sum(r["success"] for r in part),
                    mean_s=mean(r["time_s"] for r in part),
                )

            def avg(k):
                return mean(item[k] / item["n"] for item in data.values())

            results.append(
                dict(
                    policy=name,
                    rule=rule,
                    by_ct=data,
                    harm=avg("harm"),
                    success=avg("success"),
                    mean_s=mean(item["mean_s"] for item in data.values()),
                )
            )
    return results


def select(rows):
    table = summary(rows, "development", rules("development"))
    return {
        p: min(
            (r for r in table if r["policy"] == p),
            key=lambda r: (r["harm"], -r["success"], r["mean_s"]),
        )["rule"]
        for p in CHECKING
    }


def contrast(table, policy):
    """Signs of within-person differences, not separate tests for each side."""
    records = {r["rule"]: r["by_ct"] for r in table if r["policy"] == policy}
    a, b = records["estimate"], records["visible"]
    d = [a[x]["harm"] - b[x]["harm"] for x in a]
    return dict(
        less=sum(i < 0 for i in d), equal=d.count(0), more=sum(i > 0 for i in d)
    )


def run(split, folder, workers):
    folder.mkdir(exist_ok=True, parents=True)
    code = profile()
    choice = None
    if split == "evaluation":
        lock = json.loads(CHOSEN.read_text())
        if lock["code"] != code or lock["format"] != FORMAT:
            raise ValueError("The comparison changed after policy selection")
        choice = lock["choice"]
    choices = rules(split, choice)
    samples = dict(specimens(split))
    digest = study.digest(
        dict(
            split=split,
            choices=choices,
            code=code,
            specimens=[asdict(s) for s in samples.values()],
        )
    )
    stamp = folder / "source"
    if not stamp.exists():
        stamp.write_text(digest + "\n")
    if stamp.read_text().strip() != digest:
        raise ValueError("The inputs or implementation changed during this comparison")
    jobs = {
        (*pair, *arm): folder / ("-".join((*pair, *arm)) + ".json")
        for pair in samples
        for arm in ARMS
    }
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        doing = {
            pool.submit(
                trial, dest, digest, k, samples[k[:2]], choices.get(k[2], (None,))
            ): k
            for k, dest in jobs.items()
            if not dest.exists()
        }
        for f in as_completed(doing):
            f.result()
            print("finished", *doing[f], flush=True)
    rows = []
    for k, path in jobs.items():
        result = json.loads(path.read_text())
        if result["key"] != digest:
            raise ValueError("Mismatched trial")
        for r in result["rows"]:
            if k != (r["lamina"], r["case"], r["policy"], r["lens"]):
                raise ValueError("Unexpected side, case, policy or view")
            rows.append(r)
    table = summary(rows, split, choices)
    report = dict(
        format=FORMAT,
        split=split,
        source=ct.SOURCE,
        license=ct.LICENSE,
        code=code,
        key=digest,
        choices=choices,
        readings=[
            dict(
                lamina=s,
                case=n,
                ct=asdict(v.reading),
                actual=asdict(ct.Reading.exact(v.place)),
            )
            for (s, n), v in samples.items()
        ],
        summary=table,
        estimate_vs_visible={p: contrast(table, p) for p in CHECKING},
        rows=rows,
    )
    (folder / "results.json").write_text(as_json(report))
    if split == "development":
        lock = dict(format=FORMAT, code=code, development=digest, choice=select(rows))
        (folder / "choice.json").write_text(as_json(lock))
    return table


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SITES)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    for row in run(args.split, args.folder, args.workers):
        row.pop("by_ct")
        print(row)


if __name__ == "__main__":
    main()
