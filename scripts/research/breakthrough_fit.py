"""Fix the operating point on exactly two development specimens before evaluation."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .breakthrough_meter import PRIMARY_SD, measure, seeds
from .breakthrough_signal import PACKET, STRATEGIES, WINDOWS_MS, channels, corrected
from .breakthrough_trace import (
    DEVELOP,
    EVALUATE,
    label,
    read,
    references,
    selected,
    velocity,
)
from .laminotomy_policy import ALONG

TARGET_US = 200000
PER_FALSE = 10  # at most one premature alarm per ten operations, in aggregate
RULES = Path(__file__).resolve().parents[2] / "benchmarks/breakthrough-rules.json"


def limits(name):
    """Fixed steps in native units. None is an explicit silent control."""
    if name in ("loss", "fraction"):
        return np.arange(1, 201) / 100.0  # N or fraction
    if name.startswith("axial"):
        return np.arange(1, 401) / 200.0  # N
    if name.startswith("angle"):
        return np.arange(1, 159) / 100.0  # radians
    if name in STRATEGIES["descent"]:
        return np.arange(1, 141) / 20.0  # mm/s
    return np.arange(1, 401) / 20.0  # W


def scan(score, levels, first_s, gap_s):
    """Per threshold: first timely hit, first hit before crossing, false alerts, delay.

    A new alarm at i counts for thresholds in (max of 50 prior scores, score[i]].
    Difference arrays count all thresholds without quantizing measurements.
    Timestamps on the two clocks are compared as integer microseconds.
    """
    start = round(first_s * 1e6) if first_s is not None else (len(score) + 1) * 2000
    previous = maximum_filter1d(
        np.r_[0.0, score[:-1]],
        PACKET,
        origin=PACKET // 2 - 1,
        mode="constant",
        cval=0.0,
    )
    early = (np.arange(1, len(score) + 1) * 2000 < start) & (score > previous)
    left = np.searchsorted(levels, previous[early], side="right")
    right = np.searchsorted(levels, score[early], side="right")
    counts = np.bincount(left, minlength=len(levels) + 1) - np.bincount(
        right, minlength=len(levels) + 1
    )
    fp = np.cumsum(counts[:-1])

    first = np.searchsorted(np.maximum.accumulate(score), levels)
    ready = (first // PACKET + 1) * 100000
    good = (first < len(score)) & ((first + 1) * 2000 >= start)
    if gap_s is not None:
        good &= ready < round(gap_s * 1e6)
    fast = good & (ready - start <= TARGET_US)
    return np.column_stack((fast, good, fp, np.where(fast, ready - start, 0)))


def rank(row):
    fast, good, false, delay = map(int, row)
    return fast, good, -false, -delay


def best(table, levels, n):
    """Maximise timely interventions first. Do not recommend a silent alarm."""
    usable = (i for i, r in enumerate(table) if r[1] and PER_FALSE * r[2] <= n)
    return max(usable, key=lambda i: (rank(table[i]), levels[i]), default=None)


def accumulate(table, info, record, *, seed):
    signal = channels(measure(record["arm"], seed), ALONG)
    speed = velocity(record["marker_mm"], len(record["arm"]))
    for key, s in signal.items():
        for marker in (False, True):
            row = scan(
                corrected(s, speed if marker else None),
                limits(key),
                info["first_s"],
                info["first_dura_s"],
            )
            if (marker, key) in table:
                table[marker, key] += row
            else:
                table[marker, key] = row


def choices(table, n, marker):
    """Select a detector within each family, then between families."""
    options = {}
    grades = {}
    for family, names in STRATEGIES.items():
        options[family] = None
        for key in names:
            levels = limits(key)
            scores = table[marker, key]
            i = best(scores, levels, n)
            if i is None:
                continue
            grade = rank(scores[i])
            if family not in grades or grade > grades[family]:
                grades[family] = grade
                options[family] = dict(signal=key, threshold=float(levels[i]))
    champion = max(grades, key=grades.get, default=None)
    return dict(marker=marker, settings=options, selected=champion), grades


def train(folder, jobs):
    if jobs != selected("develop"):
        raise ValueError(
            "Fit requires the two designated development specimens, once in design order"
        )
    base = references()
    table = {}
    fingerprint = sha256()
    power = seeds()
    for j in jobs:
        path = folder / "develop" / (label(j) + ".npz")
        info, record = read(path, j, base[j])
        accumulate(table, info, record, seed=power[j])
        fingerprint.update(label(j).encode())
        for k in ("arm", "marker_mm"):
            fingerprint.update(record[k].astype("<f8", copy=False).tobytes())
    options = []
    grades = []
    for marker in (False, True):
        entry, quality = choices(table, len(jobs), marker)
        options.append(entry)
        if entry["selected"] is not None:
            grades.append((quality[entry["selected"]], int(marker)))
    if not grades:
        raise ValueError("No detector above a silent control within budget")
    # Same grade: use the method requiring no external marker.
    winner = max(grades, key=lambda t: t[0])[1]
    return dict(
        format="first-opening/2",
        shaft_sd_w=PRIMARY_SD,
        paired_windows_ms=list(WINDOWS_MS),
        power_seeds=dict(develop=900, evaluate=1050),
        develop=list(DEVELOP),
        evaluate=list(EVALUATE),
        development_sensors_sha256=fingerprint.hexdigest(),
        design_count=len(jobs),
        timely_ms=TARGET_US // 1000,
        maximum_false_per_trial=1 / PER_FALSE,
        quiet_ms=100,
        procedures=options,
        chosen=winner,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    spec = train(args.folder, selected("develop"))
    # Never overwrite the registered file during a repeat.
    with args.output.open("x") as out:
        json.dump(spec, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
