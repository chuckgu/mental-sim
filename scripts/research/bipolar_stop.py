"""Preserve the executed prefix of the discontinued exponential-source study.

The separate complete-study reader continues to require all eighty trials.
"""

import json
from argparse import ArgumentParser
from pathlib import Path
from .bipolar_study import Study, audit, design, PROTOCOL
from .bipolar_results import examine, TASK, ENGINE

STOP = {
    "utc": "2026-12-30T19:42:44+00:00",
    "reason": "source_distribution_and_unbounded_vapor",
    "planned": 80,
    "saved": 9,
    "revision": "94be576",
}
SOURCE = "d52da92cfc77cb999915d30e2a95216938f39a332c42944e87177e6f7015b75d"


def verify(data):
    profile = data["profile"]
    if data.get("stop") != STOP or (
        profile["protocol"],
        profile["task"],
        profile["engine"],
        profile["source"],
    ) != (PROTOCOL, TASK, ENGINE, SOURCE):
        raise ValueError("Unknown study or interruption")
    rows = data["cases"]
    full = list(design())
    actual = [Study(**r["case"]) for r in rows]
    if (
        len(full) != STOP["planned"]
        or actual != full[: STOP["saved"]]
        or any(
            set(r) != {"case", "summary", "readout", "trace_digest", "wall_s"}
            for r in rows
        )
    ):
        raise ValueError("Expected the complete, ordered, public prefix")
    checks = [examine(r) for r in rows]
    return dict(
        completed=len(rows),
        pending=len(full) - len(rows),
        paired=sum(c.n == 6 and c.with_grid(3) in actual for c in actual),
        errors={k: max(r["errors"][k] for r in checks) for k in checks[0]["errors"]},
    )


def extract(folder):
    selected = list(design())[: STOP["saved"]]
    if {p.stem for p in folder.glob("*.json")} != {c.label for c in selected} or any(
        folder.glob("*.partial")
    ):
        raise ValueError("Unknown or incomplete checkpoint set")
    profile = None
    records = []
    for c in selected:
        archived = json.loads((folder / (c.label + ".json")).read_text())
        if profile is not None and profile != archived["profile"]:
            raise ValueError("Mixed build or device")
        profile = archived["profile"]
        trial = archived["trial"]
        audit(c, trial)
        records.append({k: v for k, v in trial.items() if k != "trace"})
    data = dict(profile=profile, cases=records, stop=STOP)
    verify(data)
    return data


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--from-checkpoints", type=Path)
    args = p.parse_args()
    if args.from_checkpoints:
        data = extract(args.from_checkpoints)
        with args.archive.open("x") as output:
            output.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(verify(json.loads(args.archive.read_text())), indent=2))
