"""Read finished local /3 time series at a diagnostic visibility threshold.

The chamber, post-clearance start, 300 ms duration, collision and censoring
rules are unchanged. The registered benchmark uses 90 percent.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import math
from .wash_series import recovery, Case, design, additions
from .wash_runner import digest
from .ledgers import verify_fluid


def from_trace(row, threshold, *, q=2, half=False):
    if q not in (1, 2) or not 0 < threshold <= 1:
        raise ValueError("Expected Q in {1, 2} and a fractional threshold")
    clear = row["cleared_s"]
    if row["failure"] or clear is None or not row["floor_rays"]:
        return None
    key = ("half_" if half else "") + "floor_visible" + ("_q1" if q == 1 else "")
    start = None
    for r in row["samples_10hz"]:
        t = r["time_s"]
        if t < clear - 1.0e-8:
            continue
        if r[key] is None or r[key] < threshold:
            start = None
        elif start is None:
            start = t
        elif t - start >= 0.30 - 1.0e-8:
            return max(0.0, start - clear)
    return None


def check_samples(row):
    samples = row["samples_10hz"]
    if (
        not samples
        or digest(samples) != row["series_digest"]
        or samples[-1]["time_s"] != row["time_s"]
    ):
        raise ValueError("Missing or changed series")
    for i, sample in enumerate(samples):
        if abs(sample["time_s"] - i / 10) > 1e-7 and not (
            row["failure"]
            and i == len(samples) - 1
            and (i - 1) / 10 <= sample["time_s"] < i / 10
        ):
            raise ValueError("Unexpected 10 Hz clock")
        for key in (
            "mouth_mm",
            "transmission_q1",
            "transmission",
            "floor_visible_q1",
            "floor_visible",
            "floor_cover",
        ):
            if key not in sample:
                raise ValueError("Missing signal")
        for species in ("mineral_mm3", "marrow_mm3"):
            if not {"deposited", "aspirated"} <= sample[species].keys():
                raise ValueError("Missing material series")
    for q in (1, 2):
        for half in (False, True):
            delay = from_trace(row, 0.9, q=q, half=half)
            prefix = "half_" if half else ""
            suffix = "_q1" if q == 1 else ""
            for key, test in (
                ("after_clear_s", delay),
                (
                    "recovery_s",
                    None if delay is None else row["cleared_s"] - row["off_s"] + delay,
                ),
            ):
                actual = row[prefix + key + suffix]
                if test != actual and (
                    test is None
                    or actual is None
                    or not math.isclose(test, actual, abs_tol=1e-10)
                ):
                    raise ValueError("Stored recovery cannot be read back")


def readback(folder, group, threshold):
    from dataclasses import replace

    profile = None
    seen = {}
    checks = []

    def load(c):
        nonlocal profile
        data = json.loads((folder / (c.label + ".json")).read_text())
        if profile is None:
            profile = data["profile"]
        if data["profile"] != profile or Case(**data["case"]) != c:
            raise ValueError("Incompatible series")
        row = data["row"]
        check_samples(row)
        checks.append(verify_fluid(row["samples_10hz"]))
        seen[c] = row

    for c in design(group):
        load(c)
    for c in additions(seen, group):
        load(c)
    entries = []
    for c in design(group):
        if c.phase:
            continue
        cell = [r for k, r in seen.items() if replace(k, phase=0) == c]
        values = {}
        for q in (1, 2):
            times = [from_trace(r, threshold, q=q) for r in cell]
            values[f"q{q}"] = dict(
                after_clear_s=recovery(times),
                recovery_s=recovery(
                    [
                        None if t is None else r["cleared_s"] - r["off_s"] + t
                        for r, t in zip(cell, times, strict=True)
                    ]
                ),
            )
        entries.append(dict(label=c.label, **values))
    audit = {
        k: (sum if k == "samples" else max)(r[k] for r in checks) for k in checks[0]
    }
    return dict(
        group=group,
        threshold=threshold,
        attempts=len(seen),
        audit=audit,
        results=entries,
    )


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--group", default="controls", choices=("controls", "grid", "time", "release")
    )
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = readback(args.folder, args.group, args.threshold)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
