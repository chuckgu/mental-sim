"""Repeat the paired 1/3 mm controls after a solver implementation change.

A published controls file retains its original provenance. Grid comparisons
use 30 fresh runs from the same build as the 1/6 mm runs, after replaying
all their control histories and both reference device hashes exactly.
"""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path

from drillbench.studio.wet import Experiment, irrigate
from .wash_pairs import select
from .wash_runner import digest, single
from .wash_series import Case, GRID_CLOCKS, checkpoint, design, profile
from .wash_study import _read, _write


def cases():
    return tuple(replace(c, n=3) for c in design("grid"))


def _physics(row):
    return digest(
        {
            k: v
            for k, v in row.items()
            if k not in ("wall_s", "wall_per_sim_s", "trace_digest")
        }
    )


def _references(controls, version):
    original = controls["profile"]
    if (
        controls["group"] != "controls"
        or dict(original, source=version["source"]) != version
    ):
        raise ValueError("Controls must share hardware, settings, engine and optics")
    repeats = {Case(**x["case"]): x for x in controls["independent_repeat"]}
    required = {c for c in cases() if not c.phase and c.choice == "inside"}
    if repeats.keys() != required or len(repeats) != len(
        controls["independent_repeat"]
    ):
        raise ValueError("Missing or duplicated device controls")
    references = {}
    for cell in controls["cells"]:
        if not cell["withdraw"]:
            continue
        for p, row in zip(GRID_CLOCKS, select(cell, GRID_CLOCKS), strict=True):
            c = Case(
                cell["path"],
                cell["n"],
                cell["choice"],
                p,
                True,
                cell["half"],
                cell["variation"],
            )
            if c in references:
                raise ValueError("Duplicate control")
            device = None
            if c in repeats:
                r = repeats[c]
                checks = [a["device_digest"] for a in r["checks"]]
                if (
                    len(checks) != 2
                    or not checks[0]
                    or checks[0] != checks[1]
                    or r["history"] != row["history"]
                ):
                    raise ValueError("Device references disagree")
                device = checks[0]
            references[c] = (_physics(row), device)
    if references.keys() != set(cases()):
        raise ValueError("Missing reference clocks")
    return references


def _check(c, row, reference):
    if (
        not all(row.get(k) for k in ("history", "series_digest", "prefix"))
        or (_physics(row), row.get("trace_digest")) != reference
    ):
        raise ValueError(f"Solver replay mismatch at {c.label}")


def match(controls, version, rows):
    refs = _references(controls, version)
    if rows.keys() != refs.keys():
        raise ValueError("Expected exactly the paired clocks")
    for c, row in rows.items():
        _check(c, row, refs[c])
    cells = []
    for c in cases():
        if c.phase:
            continue
        params = asdict(c)
        del params["phase"]
        cells.append(
            dict(
                **params,
                offset_us=[p * 1000 for p in GRID_CLOCKS],
                measurements=[rows[replace(c, phase=p)] for p in GRID_CLOCKS],
            )
        )
    return dict(
        group="matched",
        profile=version,
        original_source=controls["profile"]["source"],
        attempts=len(rows),
        cells=cells,
    )


def verify(controls, matched, version):
    """Reconstruct the artifact and check it against both input versions."""
    rows = {}
    for cell in matched["cells"]:
        for p, row in zip(GRID_CLOCKS, select(cell, GRID_CLOCKS), strict=True):
            rows[Case(cell["path"], cell["n"], cell["choice"], p)] = row
    if digest(matched) != digest(match(controls, version, rows)):
        raise ValueError("Mismatched replication file")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    controls = json.loads(args.controls.read_text())
    version = profile()
    refs = _references(controls, version)
    args.work.mkdir(parents=True, exist_ok=True)
    rows = {}
    tapes = {}
    for c in cases():
        if not (args.work / (c.label + ".json")).is_file():
            if c.path not in tapes:
                trial = Experiment(width=0.0 if c.path == "narrow" else 3.0)
                tapes[c.path] = irrigate(trial, withdraw=True, capture=False)
            print("start", c.label, flush=True)
            row = single(c, tapes[c.path], verify=refs[c][1] is not None)
            checkpoint(args.work, version, c, lambda: row)
        rows[c] = _read(args.work, version, c)
        _check(c, rows[c], refs[c])
        print("matched", len(rows), len(refs), c.label, flush=True)
    _write(args.out, match(controls, version, rows))


if __name__ == "__main__":
    main()
