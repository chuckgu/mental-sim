"""Reduce the development videos, optionally cross-checking a separate recording."""

from argparse import ArgumentParser
import json
from pathlib import Path

from drillbench.studio.field_view import dark_fraction
from .occult_area import VALID
from .occult_development import OFFSETS, arms, frames, version
from .occult_fit import Example, terminal_study
from .occult_results import check_end, audit
from .occult_runs import read


def numbers(example):
    key = (example.r_out, example.pair_source, example.dry)
    if key not in OFFSETS:
        raise ValueError("Not a development movie")
    return [*key, OFFSETS[key], example.counts[0], *example.counts[-4:]]


def compare(rows, reference):
    """Only a consistency check. No adjustments from reference data."""

    def ordered(data):
        rows = {tuple(r[:3]): r for r in data}
        if len(data) != len(OFFSETS) or rows.keys() != OFFSETS.keys():
            raise ValueError("Expected each development record once")
        for key, offset in OFFSETS.items():
            r = rows[key]
            if (
                len(r) != 9
                or r[3] != offset
                or type(r[2]) is not bool
                or any(type(x) is not int or not 0 <= x <= VALID for x in r[4:])
            ):
                raise ValueError("Invalid development clock or count")
            yield from r[4:]

    a = ordered([numbers(x) for x in rows])
    b = ordered(reference)
    delta = [x - y for x, y in zip(a, b, strict=True)]
    if max(map(abs, delta)) > 2:
        raise ValueError(f"Recordings disagree beyond byte quantization: {delta}")
    return delta


def example(folder, arm, profile):
    obj = read(folder, arm, profile)
    report = obj["record"]
    trace = report["trace"]
    check_end(report["final"], trace[-1])
    audit(arm, report["final"], trace)
    audit(arm, report["before"], trace[:231])
    f = arm.fixture
    counts = tuple(round(dark_fraction(o.view) * VALID) for o in frames(obj))
    return Example(f.r_out, f.source, f.dry, counts)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    v = version()
    rows = []
    for a in arms():
        row = example(args.folder, a, v)
        print("bins", *numbers(row))
        rows.append(row)
    if args.compare:
        delta = compare(rows, json.loads(args.compare.read_text()))
        print("signed differences", delta)
    study = terminal_study(rows)
    print("endpoint", study["status"], study["rule"])
    with args.out.open("x") as out:
        json.dump(study, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
