"""Recheck the 09ee11b release experiment from its synthetic summaries, without CUDA.

The optional raw run folder is only needed to export the last four RGB samples.
No viewing, fluid or decision kernel from the simulator is imported here.
"""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, median
import math
import json

PROFILE = "fe0b1529292f05658b898c4d6a0cbd2e699bb5d26f9c8e038e21300ea4c98acf"
DEVELOPMENT = "8c10eb1f3ff10c52471bf2af8a10955fbebade942e800826adc16447011e62a3"
OUTLETS = (0.061, 0.143, 0.463)
SOURCES = (8.3, 28.0, 49.1)
STRATEGIES = ("fixed50", "fixed75", "colour50", "colour60", "hold")
ENDINGS = ("image", "release", "refer", "area")
VALID = 540


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


@lru_cache(maxsize=1)
def bounds():
    p = Path(__file__).resolve().parents[2] / "benchmarks" / "occult_development.json"
    b = p.read_bytes()
    require(sha256(b).hexdigest() == DEVELOPMENT, "Unknown development set")
    examples = json.loads(b)["examples"]
    d, v = (
        [n for row in examples if row["dry"] is dry for n in row["counts"][-4:]]
        for dry in (True, False)
    )
    require(len(d) == len(v) == 16 and max(d) < min(v), "No separation")
    return max(d), min(v)


def area(counts):
    s0, s1 = bounds()
    require(
        len(counts) == 4 and all(type(n) is int and 0 <= n <= VALID for n in counts),
        "Invalid dark bins",
    )
    if max(counts) <= s0:
        return "dry"
    if min(counts) >= s1:
        return "bleeding"
    return "unchecked"


def colour(tail):
    require(
        len(tail) == 4
        and all(len(rgb) == 3 and all(0 <= x <= 1 for x in rgb) for rgb in tail),
        "Invalid RGB tail",
    )
    if all(g >= 0.90 for _, g, _ in tail):
        return "dry"
    return "bleeding" if all(g < 0.90 * r for r, g, _ in tail) else "unchecked"


def components(part, wait):
    counts = part["last_four"]
    c, b, d = (area(counts[k]) for k in ("combined", "blood", "dust"))
    require(
        all(
            max(x, y) <= z
            for x, y, z in zip(
                counts["blood"], counts["dust"], counts["combined"], strict=True
            )
        )
        and part["end_dust_fraction"] == counts["dust"][-1] / VALID,
        "Inconsistent optical components",
    )
    if not wait:
        require(
            part["blood_only"] == b
            and part["dust_only"] == d
            and part["dust_required"] == (c == "bleeding" and b != "bleeding")
            and part["dust_sufficient"] == (c == d == "bleeding"),
            "Wrong dust attribution",
        )
    return c


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)


def latent(fixture, release):
    dry = fixture["dry"]
    area_mm2, vein = release["exposed_mm2"], release["vein_open"]
    p = release["end_mmhg"]
    require(
        area_mm2 >= 0 and type(vein) is bool and not (dry and vein) and p >= 0,
        "Invalid exposed surface",
    )
    source = 8.3 if dry else fixture["source"]
    g = area_mm2 * (3.0e-5 if dry else 1.0e-4) + (0.1 if vein else 0.0)
    unloaded = g * source
    actual = g * max(source - p, 0.0)
    require(
        close(unloaded, release["latent_bleed_ml_min"])
        and close(actual, release["end_ml_min"])
        and release["pressure_suppressed"] == (unloaded > 0 and actual == 0),
        "Unloaded flow is inconsistent",
    )
    return unloaded


def design():
    for k in product(OUTLETS, SOURCES, (False, True)):
        for s in STRATEGIES:
            yield (*k, s, False)
        yield (*k, "fixed50", True)


def index(rows):
    out = {}
    for r in rows:
        f = r["fixture"]
        key = f["r_out"], f["source"], f["dry"], r["strategy"], "wait" in r["results"]
        require(
            type(f["dry"]) is bool and key not in out, "Duplicate or invalid fixture"
        )
        out[key] = r
    require(set(out) == set(design()), "Incomplete release experiment")
    return out


def label(key):
    p, q, dry, s, wait = key
    return f"{p:.3f}-{q:.1f}-{'dry' if dry else 'vein'}-{s}-{'wait' if wait else 'release'}"


def recovery(times):
    k = sum(t is not None for t in times)
    n = len(times)
    t = sorted(math.inf if v is None else v for v in times)
    return dict(
        recovered=k,
        attempts=n,
        median_s=median(t) if k > n / 2 else None,
        median_lower_bound_s=t[k - 1] if k == n / 2 else None,
        minimum_s=t[0] if k else None,
        maximum_s=t[-1] if k == n else None,
    )


def evidence(raw, row):
    """Bind compact colour evidence to its source trace before discarding pixels."""
    trace = raw["record"]["trace"]
    require(
        raw["checksum"] == digest(raw["record"])
        and row["history"] == digest(trace)
        and row["executed"] == raw["executed"]
        and digest(raw["profile"]) == PROFILE,
        "Wrong raw history",
    )

    def tail(t):
        selected = [v for v in trace if t - 0.3 <= v["time_s"] <= t]
        require(
            [x["time_s"] for x in selected]
            == [(10 * t - k) / 10 for k in (3, 2, 1, 0)],
            "Wrong observation clock",
        )
        return [r["observation"]["transmission_rgb"] for r in selected]

    return dict(
        early=tail(23) if row["before"] else None,
        late=tail(30) if row["components"] else None,
    )


def check_verdict(s, audit, fixture, expected):
    rates = audit["release"]
    at_zero = latent(fixture, rates)
    risk = at_zero > 0.10
    require(
        expected in ("dry", "bleeding", "unchecked")
        and s["finish"] == expected
        and close(s["latent_bleed_ml_min"], at_zero)
        and close(s["end_pressure_mmhg"], rates["end_mmhg"])
        and close(s["end_blood_ml_min"], rates["end_ml_min"]),
        "Inconsistent terminal measurement",
    )
    ready = s["cut_complete"] and s["cleared_s"] is not None
    require(
        s["missed_bleed"] == (expected == "dry" and risk)
        and s["unnecessary_handoff"] == (expected == "bleeding" and not risk)
        and s["unchecked"] == (expected == "unchecked")
        and s["completed"] == (ready and expected != "unchecked"),
        "Changed score",
    )
    require(
        0 <= s["pressure_above_37_s"] <= s["time_s"]
        and (s["max_pressure_mmhg"] > 37) == (s["pressure_above_37_s"] > 0),
        "Inconsistent pressure alarm",
    )


def check_record(key, row, tails):
    r, source, dry, strategy, wait = key
    f = row["fixture"]
    shift = (SOURCES.index(source) - OUTLETS.index(r)) % 3
    require(
        row["offset_ms"] == (0, 3, 6)[shift]
        and row["mode"] == ("pressure" if strategy == "hold" else "rgb"),
        "Incorrect clock or sensor",
    )
    outcomes = row["results"]
    require(
        set(outcomes) == ({"wait"} if wait else set(ENDINGS)), "Incomplete decisions"
    )
    final = outcomes["wait" if wait else "release"]
    reason = final["stop_reason"]
    before = row["before"]
    part = row["components"]
    require(
        (part is not None) == (reason == "finish") == bool(tails["late"])
        and (before is not None) == (final["time_s"] > 23) == bool(tails["early"]),
        "Missing terminal frames",
    )
    require(
        (row["drain"] is not None)
        == (row["area"] is not None)
        == (part is not None and not wait),
        "Missing release interval",
    )
    for t, a in ((tails["early"], before), (tails["late"], row["audit"])):
        if t:
            require(
                a["sight"]["field_rgb"]["combined"] == t[-1], "Different terminal RGB"
            )
    if reason == "finish":
        require(final["time_s"] == 30, "Incomplete observation")
        last = colour(tails["late"])
        spatial = components(part, wait)
        if not wait:
            z = row["area"]
            require(
                z["last"] == part["last_four"]["combined"][-1]
                and close(z["increase"], (z["last"] - z["first"]) / VALID),
                "Wrong bin count at release",
            )
    elif reason == "hemostasis":
        require(final["time_s"] == final["hemostasis_s"], "Handoff was delayed")
        last = spatial = "bleeding"
    else:
        require(
            reason in ("air_ingress", "timeout", "tool_collision"),
            "Unknown stop reason",
        )
        last = spatial = "unchecked"
    for name, s in outcomes.items():
        early = before is not None and name in ("image", "refer")
        if early:
            require(
                s["time_s"] == 23 and s["stop_reason"] == "finish",
                "Incorrect prefix decision",
            )
            expected = "bleeding" if name == "refer" else colour(tails["early"])
        else:
            expected = spatial if name == "area" else last
        check_verdict(s, before if early else row["audit"], f, expected)


def counts(samples):
    def total(k):
        return sum(x[k] for x in samples)

    n = len(samples)
    risk = sum(x["latent_bleed_ml_min"] > 0.10 for x in samples)
    complete = sum(
        x["completed"] and not x["missed_bleed"] and not x["unnecessary_handoff"]
        for x in samples
    )
    return dict(
        attempts=n,
        at_risk=risk,
        dry=n - risk,
        missed_bleed=total("missed_bleed"),
        unnecessary_handoff=total("unnecessary_handoff"),
        unchecked=total("unchecked"),
        completed=total("completed"),
        correct_completed=complete,
        reached_clearance=sum(x["cleared_s"] is not None for x in samples),
        requested=sum(x["hemostasis_s"] is not None for x in samples),
        failures=sum(x["failure"] is not None for x in samples),
        pressure_violations=sum(x["pressure_above_37_s"] > 0 for x in samples),
        over_37_s=math.fsum(x["pressure_above_37_s"] for x in samples),
        peak_mmhg=max(x["max_pressure_mmhg"] for x in samples),
        mean_blind_s=mean(x["blind_cutting_s"] for x in samples),
        mean_blood_ml=mean(x["blood_ml"] for x in samples),
        recovery=recovery([x["recovery_s"] for x in samples]),
        recovery_q1=recovery([x["combined_q1_recovery_s"] for x in samples]),
    )


def compare(rows, strategy, ending):
    selected = [r for k, r in rows.items() if k[3:] == (strategy, ending == "wait")]

    def extract(r):
        return r["results"][ending]

    expected = dict(
        strategy=strategy,
        ending=ending,
        **counts([extract(r) for r in selected]),
        by_outlet={
            str(p): counts([extract(r) for r in selected if r["fixture"]["r_out"] == p])
            for p in OUTLETS
        },
    )
    if ending == "area":
        seen = [r for r in selected if r["components"] is not None]
        need = [r for r in seen if r["components"]["dust_required"]]
        expected["attribution"] = dict(
            observed=len(seen),
            dust_required=len(need),
            dust_required_unnecessary=sum(
                extract(r)["unnecessary_handoff"] for r in need
            ),
            dust_sufficient=sum(r["components"]["dust_sufficient"] for r in seen),
        )
    return expected


def reconcile(bundle, frames):
    require(digest(bundle["profile"]) == PROFILE, "Unknown engine snapshot")
    d, b = bounds()
    require(
        bundle["area_rule"] == dict(dry_max=d, vein_min=b)
        and bundle["separation"] == "separated",
        "Changed development limits",
    )
    rows = index(bundle["records"])
    histories = {r["history"] for r in rows.values()}
    require(set(frames) == histories, "Expected one tail per history")
    for k, r in rows.items():
        check_record(k, r, frames[r["history"]])
        base = (*k[:3], "fixed50", False)
        if k[-1]:
            require(r["prefix"] == rows[base]["prefix"], "Unmatched time control")
        if r["executed"] != label(k):
            require(
                k[3] in ("colour50", "colour60")
                and r["executed"] == label(base)
                and r["history"] == rows[base]["history"],
                "Wrong shared trajectory",
            )
    n = len({r["executed"] for r in rows.values()})
    require(bundle["executions"] == n, "Wrong execution count")
    expected = [
        compare(rows, s, e)
        for s in STRATEGIES
        for e in (*ENDINGS, "wait")
        if e != "wait" or s == "fixed50"
    ]
    require(
        digest(expected) == digest(bundle["comparisons"]),
        "Counts or summary statistics changed",
    )
    return dict(
        attempts=len(rows),
        executions=n,
        decisions=sum(len(r["results"]) for r in rows.values()),
        comparisons=len(expected),
        outlet_summaries=len(expected) * len(OUTLETS),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("colours", type=Path)
    p.add_argument(
        "--records",
        type=Path,
        help="Extract the colour file from the original local histories",
    )
    a = p.parse_args()
    bundle = json.loads(a.results.read_text())
    if a.records:
        frames = {}
        for key, r in index(bundle["records"]).items():
            raw = json.loads((a.records / (label(key) + ".json")).read_text())
            tail = evidence(raw, r)
            require(frames.setdefault(r["history"], tail) == tail, "Conflicting tails")
    else:
        frames = json.loads(a.colours.read_text())
    print(json.dumps(reconcile(bundle, frames)))
    if a.records:
        with a.colours.open("x") as out:
            json.dump(frames, out, allow_nan=False, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
