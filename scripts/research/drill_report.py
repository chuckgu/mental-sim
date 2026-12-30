"""Replay published heat balances and compare only paired resolutions, on CPU."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
import json

from . import drill_series as study

READINGS = ("canal_c", "above_43_s", "above_47_s", "fluid_c")


def validate(bundle, wall, archive):
    expected = study.identify(wall, archive)
    if expected != bundle["profile"]:
        raise ValueError("Unknown heat solver or mismatched inputs")
    records = study.archive_map(archive)
    data = {}
    for packet in bundle["rows"]:
        c = study.Case(**packet["case"])
        if c in data:
            raise ValueError("Duplicate arm")
        data[c] = packet["branches"]
        study.verify(
            study.stops(records[c.stream]), c, study.prescribe(c, wall), data[c]
        )
    required = study.primary()
    chosen = study.selection({c: data[c] for c in required if c in data})
    if (
        set(data) != set(required) | set(study.refine(chosen))
        or [c.label for c in chosen] != bundle["selected"]
    ):
        raise ValueError("Missing or extra comparisons")
    return data, chosen


def extent(rows, metric):
    values = [x[metric] for x in rows]
    return [min(values), max(values)]


def envelopes(data):
    """Report observed durations plus the number still warm at the last step."""
    study.selection({c: data[c] for c in study.primary() if c in data})
    result = []
    for tool, medium in product(study.TOOLS, study.MEDIA):
        group = [
            c
            for c in study.primary()
            if (c.tool, c.medium) == (tool, medium) and not c.control
        ]
        reference = study.base(tool, medium)
        for i, depth in enumerate(study.LEVELS):
            rows = [data[c][i] for c in group]
            if any(x["target_mm"] != depth for x in rows):
                raise ValueError("Mixed residual depths")
            result.append(
                dict(
                    tool=tool,
                    medium=medium,
                    target_mm=depth,
                    cases=len(rows),
                    reference={k: data[reference][i][k] for k in READINGS},
                    **{k: extent(rows, k) for k in READINGS},
                    open_43=sum(x["open_43"] for x in rows),
                    open_47=sum(x["open_47"] for x in rows),
                    peak_after_cut=sum(x["peak_s"] > x["at_s"] + 1.0e-8 for x in rows),
                )
            )
    return result


def boundary_effects(data):
    """Change exactly one input in each pair. Positive means right minus left."""
    powered = [c for c in study.primary() if not c.control]
    table = []
    for tool, medium in product(study.TOOLS, study.MEDIA):
        inputs = [("share", 5, 30)]
        if medium != "air":
            inputs.extend((("spin", 5, 95), ("after", 50, 95), ("release", 50, 100)))
        if medium == "flow":
            inputs.append(("medium", "flow", "still"))
        group = [c for c in powered if (c.tool, c.medium) == (tool, medium)]
        for key, left, right in inputs:
            pairs = [
                (c, replace(c, **{key: right}))
                for c in group
                if getattr(c, key) == left
            ]
            if not pairs or any(a not in data or b not in data for a, b in pairs):
                raise ValueError("Incomplete boundary pair")
            for i, target in enumerate(study.LEVELS):
                values = [(data[a][i], data[b][i]) for a, b in pairs]
                if any(
                    a["target_mm"] != target or b["target_mm"] != target
                    for a, b in values
                ):
                    raise ValueError("Inconsistent residual thickness")
                deltas = [{k: b[k] - a[k] for k in READINGS} for a, b in values]
                bounds = {k: extent(deltas, k) for k in READINGS}
                peaks = [(a["canal_c"], b["canal_c"]) for a, b in values]
                for t in (43, 47):
                    bounds[f"gained_{t}"] = sum(a <= t < b for a, b in peaks)
                    bounds[f"lost_{t}"] = sum(b <= t < a for a, b in peaks)
                table.append(
                    dict(
                        tool=tool,
                        medium=medium,
                        target_mm=target,
                        parameter=key,
                        left=left,
                        right=right,
                        cases=len(values),
                        warmer=sum(b > a for a, b in peaks),
                        cooler=sum(b < a for a, b in peaks),
                        **bounds,
                    )
                )
    return table


def differences(data, chosen):
    """Fine minus coarse. Other settings and residual thickness remain fixed."""
    result = []
    for c in chosen:
        for axis, n, ms in (
            ("grid", 3, 2),
            ("grid", 3, 1),
            ("time", 3, 2),
            ("time", 6, 2),
        ):
            a = replace(c, n=n, ms=ms)
            b = replace(a, n=6) if axis == "grid" else replace(a, ms=1)
            if a not in data or b not in data:
                raise ValueError("Incomplete resolution pair")
            for left, right in zip(data[a], data[b], strict=True):
                if left["target_mm"] != right["target_mm"]:
                    raise ValueError("Unpaired depths")
                result.append(
                    dict(
                        axis=axis,
                        case=a.label,
                        other=b.label,
                        target_mm=left["target_mm"],
                        **{k: right[k] - left[k] for k in READINGS},
                        **{
                            f"changed_{t}": (left["canal_c"] > t)
                            != (right["canal_c"] > t)
                            for t in (43, 47)
                        },
                    )
                )
    return result


def results(bundle, wall, archive):
    data, chosen = validate(bundle, wall, archive)
    ledgers = [
        r[key] for rows in data.values() for r in rows for key in ("stop", "end")
    ]
    errors = {
        k: max(abs(q[k]) for q in ledgers)
        for k in ("error_j", "water_error_j", "bone_error_j")
    }
    return dict(
        cases=len(data),
        balances=len(ledgers),
        max_abs_j=errors,
        envelopes=envelopes(data),
        boundary_effects=boundary_effects(data),
        differences=differences(data, chosen),
    )


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("series", "film", "work"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    data = results(
        json.loads(args.series.read_text()),
        study.read_film(args.film),
        json.loads(args.work.read_text()),
    )
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
