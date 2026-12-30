"""Matched physical and optical differences in the three /3 follow-ups."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

from .wash_pairs import select
from .wash_replication import verify
from .wash_runner import digest
from .wash_series import (
    ADDITIONAL,
    Case,
    GATES,
    GRID_CLOCKS,
    PHASES,
    layout,
    stats,
    summarize,
    timing,
)


def ledger(row):
    for name in ("mineral_mm3", "marrow_mm3", "water_ml"):
        values = row[name]
        water = name == "water_ml"
        source = values["inlet" if water else "released"]
        sinks = (
            ("portal", "aspirated")
            if water
            else ("suspended", "deposited", "aspirated", "exited")
        )
        out = math.fsum(values[k] for k in sinks)
        if not math.isfinite(source) or not math.isclose(
            source, out, rel_tol=1.0e-6, abs_tol=1.0e-12
        ):
            raise ValueError("Conservation failure in " + name)


def series(cell, group):
    identity = {
        k: cell[k] for k in ("path", "n", "choice", "withdraw", "half", "variation")
    }
    if (
        group not in ("grid", "time", "release")
        or identity["half"] != (group == "time")
        or identity["n"] != (6 if group == "grid" else 3)
        or (identity["variation"] == "base") != (group != "release")
        or not identity["withdraw"]
        or (group != "grid" and identity["choice"] != "inside")
    ):
        raise ValueError("Incompatible follow-up")
    primary = GRID_CLOCKS if group == "grid" else PHASES
    phases = primary + (ADDITIONAL if cell["repeated"] else ())
    keys = [Case(phase=p, **identity) for p in phases]
    offsets = [round(timing(c).offset_s * 1.0e6) for c in keys]
    if offsets != cell["offset_us"]:
        raise ValueError("Incorrect observation clocks")
    return dict(zip(keys, cell["measurements"], strict=True))


def pair(base, other, group):
    """Pair on phase. Extra observations count for diagnostics and recovery only."""
    rows = series(other, group)
    key = next(iter(rows))
    if (
        not base["withdraw"]
        or base["variation"] != "base"
        or base["half"]
        or key.path != base["path"]
        or key.choice != base["choice"]
        or base["n"] != 3
    ):
        raise ValueError("Incompatible reference")
    phases = GRID_CLOCKS if group == "grid" else PHASES
    a = select(base, phases)
    b = [rows[replace(key, phase=p)] for p in phases]
    for r in [*a, *rows.values()]:
        ledger(r)
    for x, y in zip(a, b, strict=True):
        if x["failure"] or y["failure"]:
            continue
        for name in ("mineral_mm3", "marrow_mm3"):
            if not math.isclose(
                x[name]["released"], y[name]["released"], rel_tol=1.0e-8
            ):
                raise ValueError("Source volume changed")
    result = summarize(list(rows.values()))
    result["delta"] = {}
    for k in (
        *GATES,
        "cut_transmission",
        "cut_transmission_q1",
        "aspirated",
        "floor_mm3",
    ):
        pairs = list(zip(a, b, strict=True))
        # Never silently drop missing observations from a difference.
        result["delta"][k] = (
            stats([y[k] - x[k] for x, y in pairs])
            if all(None not in (x[k], y[k]) for x, y in pairs)
            else None
        )
    return result


def compare(controls, reference, data):
    group = data["group"]
    verify(controls, reference, data["profile"], inside=group != "grid")
    rows = {}
    results = []
    for cell in data["cells"]:
        table = series(cell, group)
        if table.keys() & rows.keys():
            raise ValueError("Duplicate setting")
        rows.update(table)
        key = next(iter(table))
        base = next(
            r
            for r in reference["cells"]
            if r["path"] == key.path and r["choice"] == key.choice
        )
        results.append(dict(case=asdict(key), stats=pair(base, cell, group)))
    if digest(layout(group, rows)) != digest(
        {k: v for k, v in data.items() if k not in ("profile", "independent_repeat")}
    ):
        raise ValueError("Summary not reproduced")
    return results


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("controls", "reference", "followup"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    results = compare(*(json.loads(path.read_text()) for path in vars(args).values()))
    print("path,choice,variation,metric,mean_change,sample_sd,units,paired")
    for row in results:
        c = row["case"]
        for k, q in row["stats"]["delta"].items():
            if k == "floor_mm3":
                scale, unit = 1.0, "mm3"
            else:
                scale, unit = 100.0, "pp"
            values = (
                [scale * q["mean"], scale * q["sd"], unit, q["n"]]
                if q
                else ["", "", unit, 0]
            )
            print(c["path"], c["choice"], c["variation"], k, *values, sep=",")


if __name__ == "__main__":
    main()
