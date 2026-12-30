"""Scorer-only optical ablation at the four end frames, on identical rays."""

import numpy as np
from drillbench.studio.field_view import combine, pack, unpack, COUNTS, dark_fraction
from .occult_area import VALID

LAST = (29.7, 29.8, 29.9, 30.0)


def _bins(v):
    return round(VALID * dark_fraction(v))


def capture(env):
    """Save the two one-component views on the private side of the recorder."""
    row = env.trace[-1]
    if row["time_s"] in LAST:
        # No device read. No callbacks receive this part of the log.
        tau = env.tau
        path = env.path.mm
        dust = combine(tau, np.zeros_like(path))
        blood = combine(np.zeros_like(tau), path)
        row["components"] = dict(
            dust=pack(dust),
            blood=pack(blood),
            dust_dark_bins=_bins(dust),
            blood_dark_bins=_bins(blood),
        )


def _verify(row):
    parts = row["components"]
    combined = unpack(row["observation"]["view"])
    counts = {"combined": _bins(combined)}
    for name in ("dust", "blood"):
        v = unpack(parts[name])
        if np.any(v < combined) or np.any(v[COUNTS == 0]):
            raise ValueError("Removing a component cannot darken the view")
        mean = np.average(v.reshape(-1, 3), axis=0, weights=COUNTS.ravel()) / 255.0
        if not np.allclose(mean, row["field"][name], rtol=0, atol=0.5 / 255.0 + 1e-7):
            raise ValueError("Unexpected component mean in the private record")
        counts[name] = _bins(v)
        if parts[name + "_dark_bins"] != counts[name]:
            raise ValueError("Stale area count")
    return counts


def attribution(trace, rule, decision=None):
    if tuple(r["time_s"] for r in trace[-4:]) != LAST:
        raise ValueError("Missing component frames")
    frames = [_verify(r) for r in trace[-4:]]
    tail = {k: [r[k] for r in frames] for k in frames[0]}
    result = dict(last_four=tail, end_dust_fraction=tail["dust"][-1] / VALID)
    if decision is not None:

        def label(k):
            return rule.decide(tail[k]).status

        if label("combined") != decision:
            raise ValueError("A different report was attributed to the area rule")
        blood, dust = label("blood"), label("dust")
        result.update(
            blood_only=blood,
            dust_only=dust,
            dust_required=decision == "bleeding" and blood != "bleeding",
            dust_sufficient=decision == "bleeding" and dust == "bleeding",
        )
    return result


def table(records):
    out = dict(
        observed=0, dust_required=0, dust_required_unnecessary=0, dust_sufficient=0
    )
    for item in records:
        c = item["components"]
        if c is not None:
            out["observed"] += 1
            out["dust_required"] += int(c["dust_required"])
            out["dust_required_unnecessary"] += int(
                c["dust_required"] and item["results"]["area"]["unnecessary_handoff"]
            )
            out["dust_sufficient"] += int(c["dust_sufficient"])
    return out
