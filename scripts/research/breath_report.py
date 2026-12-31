"""Summarize measured depth and decisions without changing any task rule.

Only a real opening followed by a declaration is eligible for the paired
post-opening comparison. All attempts, including early handoffs, contribute
to the declaration and pre-declaration depth statistics.
"""

import json
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median, stdev

from drillbench.studio.laminotomy import PLAN

from .breath_study import CASES, DELAYS, GROUPS, K, SIZES, STEP_AUDIT, design, label

DURA, LIGAMENT = 0.6, 1.6
ACTIONS = ("hold", "lift")
RETREATS = ("near_still", "near_turn", "out_still", "out_turn")


def load(folder, jobs):
    rows = {}
    for job in jobs:
        if job in rows:
            raise ValueError("Repeated job")
        source = folder / (label(job) + ".json")
        item = json.loads(source.read_text())
        json.dumps(item, allow_nan=False)
        if item["job"] != asdict(job):
            raise ValueError(f"Unmatched job in {source.name}")
        if job.delay is not None and item.get("controller") != "relative-feed/1":
            raise ValueError(f"Unknown marker control in {source.name}")
        if item["outcome"] not in ("opened", "handoff", "timeout"):
            raise ValueError(f"Unknown outcome in {source.name}")
        if item["opened_mm2"] < 0 or (item["first_s"] is not None) != opened(item):
            raise ValueError(f"Inconsistent release and final opening in {source.name}")
        for gap, at in zip((DURA, LIGAMENT), item["gaps_s"], strict=True):
            if (at is not None) != (item["deepest_mm"] >= gap):
                raise ValueError(f"Inconsistent depth crossing in {source.name}")
        for action in ACTIONS:
            if (action in item) != declared(item):
                raise ValueError(f"Missing or ineligible branch in {source.name}")
        rows[job] = item
    return rows


def declared(r):
    return r["outcome"] == "opened"


def opened(r):
    return r["opened_mm2"] > 0


def false(r):
    return declared(r) and not opened(r)


def clear_through_lift(r):
    return (
        declared(r) and opened(r) and max(r["deepest_mm"], r["lift"]["peak_mm"]) < DURA
    )


def spread(values):
    v = list(values)
    if not v:
        return None
    return {
        "mean": mean(v),
        "sd": stdev(v) if len(v) > 1 else None,
        "min": min(v),
        "median": median(v),
        "max": max(v),
    }


def count(rows):
    return dict(
        n=len(rows),
        declared=sum(map(declared, rows)),
        opened=sum(map(opened, rows)),
        false_open=sum(map(false, rows)),
        partial_open=sum(
            declared(r) and 0 < r["opened_mm2"] < PLAN.need_mm2 for r in rows
        ),
        undeclared_open=sum(opened(r) and not declared(r) for r in rows),
        handoff=sum(r["outcome"] == "handoff" for r in rows),
        timeout=sum(r["outcome"] == "timeout" for r in rows),
        dura=sum(r["deepest_mm"] >= DURA for r in rows),
        ligament=sum(r["deepest_mm"] >= LIGAMENT for r in rows),
        clear_through_lift=sum(map(clear_through_lift, rows)),
        max_depth_mm=spread(r["deepest_mm"] for r in rows),
        overrun_mm=spread(max(0.0, r["deepest_mm"]) for r in rows),
        max_read_error_mm=spread(r["worst_read_error_mm"] for r in rows),
        max_tracking_error_mm=spread(
            r["max_follow_error_mm"] for r in rows if "max_follow_error_mm" in r
        ),
        decision_s=spread(r["time_s"] for r in rows),
        after_open_s=spread(
            r["time_s"] - r["first_s"] for r in rows if opened(r) and declared(r)
        ),
        peak_n=spread(r["peak_n"] for r in rows),
        max_push_mm=spread(r["max_push_mm"] for r in rows),
        limited=sum(r["limited_s"] > 0 for r in rows),
    )


def branches(rows):
    paired = [r for r in rows if declared(r) and opened(r)]
    result = dict(n=len(paired))
    for name, gap in (("dura", DURA), ("ligament", LIGAMENT)):
        result["at_risk_" + name] = sum(r["deepest_mm"] < gap for r in paired)
    for arm in ACTIONS:
        record = {}
        for name, gap in (("dura", DURA), ("ligament", LIGAMENT)):
            record["new_" + name] = sum(
                r["deepest_mm"] < gap <= r[arm]["peak_mm"] for r in paired
            )
            record["any_" + name] = sum(r[arm]["peak_mm"] >= gap for r in paired)
            record["stopped_" + name] = sum(
                r[arm]["stopped_mm"] is not None and r[arm]["stopped_mm"] >= gap
                for r in paired
            )
        for key in (
            "peak_mm",
            "stopped_mm",
            "stopped_n",
            "after_settling_n",
            "raised_mm",
        ):
            values = [r[arm][key] for r in paired if r[arm][key] is not None]
            record[key] = spread(values)
        record["no_stop"] = sum(r[arm]["stopped_n"] is None for r in paired)
        record["limited"] = sum(r[arm]["limited_s"] > 0 for r in paired)
        result[arm] = record
    changes = [
        r["lift"]["stopped_n"] - r["hold"]["stopped_n"]
        for r in paired
        if all(r[a]["stopped_n"] is not None for a in ACTIONS)
    ]
    result.update(
        force_pairs=len(changes),
        lift_higher_stopped_n=sum(x > 0 for x in changes),
        lift_minus_hold_n=spread(changes),
    )
    return result


def resolution(rows, refined):
    """Positive changes are from the 1/3 mm, 2 ms reference to the finer run."""
    pairs = [(rows[replace(j, grid=3, dt=0.002)], rows[j]) for j in refined]
    deltas = [b["deepest_mm"] - a["deepest_mm"] for a, b in pairs]
    stats = dict(
        n=len(pairs),
        mean_delta_mm=mean(deltas),
        max_abs_delta_mm=max(map(abs, deltas)),
        abs_delta_mm=spread(map(abs, deltas)),
        result=count([b for _, b in pairs]),
    )
    for name, fn in [
        ("dura", lambda x: x["deepest_mm"] >= DURA),
        ("ligament", lambda x: x["deepest_mm"] >= LIGAMENT),
        ("false", false),
        ("declared", declared),
        ("clear_through_lift", clear_through_lift),
    ]:
        stats[name + "_new"] = sum(not fn(a) and fn(b) for a, b in pairs)
        stats[name + "_flips"] = sum(fn(a) != fn(b) for a, b in pairs)
    return stats


def contiguous_limit(passes):
    """Last tested lag reached from zero without crossing any failed setting."""
    lag = None
    for delay, ok in zip(DELAYS, passes, strict=True):
        if not ok:
            break
        lag = delay
    return lag


def matches(ref, start):
    """The oracle branch must first reproduce the physical opening exactly."""
    return (
        opened(ref)
        and start["job"] == ref["job"]
        and start["outcome"] == "first"
        and start["first_s"] == ref["first_s"]
        and 0 < start["opened_mm2"] <= ref["opened_mm2"]
        and start["deepest_mm"] <= ref["deepest_mm"] + 1e-9
    )


def instant(rows, starts, jobs):
    pairs = [(rows[j], starts[j]) for j in jobs if opened(rows[j])]
    if not all(matches(r, early) for r, early in pairs):
        raise ValueError("Breakthrough was not reproduced")
    marked = [r for r, _ in pairs if declared(r) and r["gaps_s"][0] is not None]
    out = dict(
        n=len(pairs),
        declared=sum(declared(r) for r, _ in pairs),
        to_dura_s=spread(r["gaps_s"][0] - r["first_s"] for r in marked),
        warning_late_s=spread(r["time_s"] - r["gaps_s"][0] for r in marked),
    )
    for arm in ACTIONS:

        def crossed(early, gap, action=arm):
            return max(early["deepest_mm"], early[action]["peak_mm"]) >= gap

        out[arm] = dict(
            dura=sum(crossed(e, DURA) for _, e in pairs),
            ligament=sum(crossed(e, LIGAMENT) for _, e in pairs),
            stopped_n=spread(
                e[arm]["stopped_n"] for _, e in pairs if e[arm]["stopped_n"] is not None
            ),
            avoided_before_declaration=sum(
                declared(r) and r["deepest_mm"] >= DURA and not crossed(e, DURA)
                for r, e in pairs
            ),
            caused_before_declaration=sum(
                declared(r) and r["deepest_mm"] < DURA and crossed(e, DURA)
                for r, e in pairs
            ),
        )
    return out


def retreat(rows, mode):
    movements = [r["withdrawals"][mode] for r in rows]
    data = dict(
        n=len(rows),
        arrivals=sum(t["arrival_s"] is not None for t in movements),
        exits=sum(t["exit_s"] is not None for t in movements),
        stayed_out=sum(
            t["exit_s"] is not None and t["reentry_s"] is None for t in movements
        ),
        end_outside=sum(t["end_clearance_mm"] >= 0 for t in movements),
        stopped_count=sum(t["stopped_n"] is not None for t in movements),
        settled_count=sum(t["settled_n"] is not None for t in movements),
    )
    for name, gap in (("dura", DURA), ("ligament", LIGAMENT)):
        data["at_risk_" + name] = sum(r["deepest_mm"] < gap for r in rows)
        data["new_" + name] = sum(
            r["deepest_mm"] < gap <= t["peak_mm"]
            for r, t in zip(rows, movements, strict=True)
        )
    for k in (
        "goal_mm",
        "raised_mm",
        "arrival_s",
        "exit_s",
        "end_clearance_mm",
        "peak_n",
        "stopped_n",
        "settled_n",
        "removed_mm3",
        "peak_mm",
        "on_s",
    ):
        data[k] = spread(t[k] for t in movements if t[k] is not None)
    return data


def withdrawal_change(old, new, mode):
    """Pair the same branches. An earlier crossing cannot be undone by raising."""
    pairs = []
    for left, right in zip(old, new, strict=True):
        a = left["withdrawals"][mode]
        b = right["withdrawals"][mode]
        if left["job"] != right["job"] or a["goal_mm"] != b["goal_mm"]:
            raise ValueError("Not the same withdrawal")
        pairs.append((a, b, left["deepest_mm"]))
    out = dict(
        n=len(pairs),
        max_load_delta_n=max(abs(a["peak_n"] - b["peak_n"]) for a, b, _ in pairs),
        max_depth_delta_mm=max(abs(a["peak_mm"] - b["peak_mm"]) for a, b, _ in pairs),
    )
    tests = (
        ("stayed_out", lambda m, d: m["exit_s"] is not None and m["reentry_s"] is None),
        ("dura", lambda m, d: d < DURA <= m["peak_mm"]),
        ("ligament", lambda m, d: d < LIGAMENT <= m["peak_mm"]),
    )
    for name, read in tests:
        flags = [(read(a, d), read(b, d)) for a, b, d in pairs]
        key = name if name == "stayed_out" else "new_" + name
        out[key] = [sum(x[i] for x in flags) for i in range(2)]
        out[name + "_flips"] = sum(x != y for x, y in flags)
    return out


def withdrawal_report(folder, rows):
    ids = {j: i for i, j in enumerate(rows)}
    saved = []
    raw = []
    refined = {"1000": [], "500": []}
    steps = []
    fields = (
        "goal_mm",
        "raised_mm",
        "arrival_s",
        "exit_s",
        "reentry_s",
        "end_clearance_mm",
        "peak_n",
        "stopped_n",
        "peak_mm",
        "removed_mm3",
        "on_s",
        "duration_s",
        "accepted_steps",
        "work_nmm",
        "overlap_mm",
        "balance_n",
        "support_speed_mm_s",
    )
    for j in design("primary"):
        if j.size != 1.1 or j.k is None or not declared(rows[j]):
            continue
        r = json.loads((folder / "withdraw" / (label(j) + ".json")).read_text())
        # Check the entire pre-branch trajectory summary, down to the
        # numerical residuals. Never align merely by the time of the report.
        if {k: v for k, v in r.items() if k != "withdrawals"} != {
            k: v for k, v in rows[j].items() if k not in ACTIONS
        }:
            raise ValueError(f"Changed pre-withdrawal run {label(j)}")
        saved.append(r)
        raw.append(dict(trial=ids[j], **r["withdrawals"]))
        audit = json.loads((folder / "steps" / (label(j) + ".json")).read_text())
        record = audit.pop("steps")
        if audit != {k: v for k, v in r.items() if k != "withdrawals"}:
            raise ValueError(f"Changed pre-refinement run {label(j)}")
        expected = {"2000", *refined} | ({"250"} if j == STEP_AUDIT else set())
        if set(record) != expected:
            raise ValueError(f"Incomplete clock comparison {label(j)}")
        original = r["withdrawals"]["out_still"]
        check = record["2000"]["out_still"]
        if any(check[k] != v for k, v in original.items()):
            raise ValueError(f"Did not reproduce stopped withdrawal {label(j)}")
        for us, branches_at_dt in record.items():
            modes = RETREATS if us in refined else ("out_still",)
            if set(branches_at_dt) != set(modes):
                raise ValueError(f"Missing action {label(j)}")
            if us in refined:
                refined[us].append(dict(audit, withdrawals=branches_at_dt))
            for mode in modes:
                result = branches_at_dt[mode]
                if abs(result["duration_s"] - 5.0) > 1e-8 or result[
                    "accepted_steps"
                ] < 5000000 // int(us):
                    raise ValueError("Incomplete respiratory period")
                steps.append([ids[j], int(us), mode, *(result[f] for f in fields)])
    groups = []
    comparisons = []
    for k in K:
        for only_real in (False, True):
            group = [
                r for r in saved if r["job"]["k"] == k and (opened(r) or not only_real)
            ]
            modes = {mode: retreat(group, mode) for mode in RETREATS}
            groups.append(dict(k=k, require_hole=only_real, **modes))
        for old_us, new_us in (("2000", "1000"), ("1000", "500")):
            pair = [
                [r for r in runs if r["job"]["k"] == k and opened(r)]
                for runs in (refined.get(old_us, saved), refined[new_us])
            ]
            differences = {mode: withdrawal_change(*pair, mode) for mode in RETREATS}
            comparisons.append(
                dict(k=k, dt_us=[int(old_us), int(new_us)], **differences)
            )
    return dict(
        by_support=groups,
        rows_zero_based=raw,
        comparisons_real_openings=comparisons,
        steps_zero_based=dict(
            columns=["trial", "step_us", "action", *fields], rows=steps
        ),
    )


def untracked(rows, starts):
    out = []
    primary = list(design("primary"))
    for k in (None, *K):
        for size in (*SIZES, "moving"):
            jobs = [
                j
                for j in primary
                if j.k == k and (j.size > 0 if size == "moving" else j.size == size)
            ]
            subset = [rows[j] for j in jobs]
            out.append(
                dict(
                    k=k,
                    size=size,
                    approach=count(subset),
                    tail=branches(subset),
                    at_opening=instant(rows, starts, jobs),
                )
            )
    return out


def tracking(rows):
    out = []
    jobs = list(design("tracking"))
    for k in K:
        for predict in (False, True):
            settings = []
            for delay in DELAYS:
                ids = [
                    j
                    for j in jobs
                    if j.k == k and j.delay == delay and j.predict == predict
                ]
                moving = [rows[j] for j in ids if j.size > 0]
                trials = [rows[j] for j in ids]
                sizes = [
                    dict(size=size, **count([rows[j] for j in ids if j.size == size]))
                    for size in SIZES
                ]
                settings.append(
                    dict(
                        delay=delay,
                        by_size=sizes,
                        all=count(trials),
                        moving=count(moving),
                        tail=branches(moving),
                    )
                )
            passes = [s["all"]["clear_through_lift"] == s["all"]["n"] for s in settings]
            out.append(
                dict(
                    k=k,
                    predict=predict,
                    delay_limit=contiguous_limit(passes),
                    settings=settings,
                )
            )
    return out


def compare_prediction(rows, jobs):
    """Count both directions of change for matched profiles at a fixed lag."""
    old = [rows[j] for j in jobs]
    new = [rows[replace(j, predict=True)] for j in jobs]

    def change(predicate):
        flags = [(predicate(x), predicate(y)) for x, y in zip(old, new, strict=True)]
        return dict(
            prevented=sum(x and not y for x, y in flags),
            introduced=sum(y and not x for x, y in flags),
        )

    return dict(
        hold_last=count(old),
        predict=count(new),
        dura=change(lambda r: r["deepest_mm"] >= DURA),
        false_open=change(false),
    )


def paired_tracking(rows):
    # Compare on the same moving cases with a finite support, leaving the
    # immobile controls and refined grids in their own strata.
    base = [j for j in design("primary") if j.k is not None and j.size > 0]
    return dict(
        untracked=count([rows[j] for j in base]),
        lags=[
            dict(
                delay=d, **compare_prediction(rows, [replace(j, delay=d) for j in base])
            )
            for d in DELAYS
        ],
    )


def recoil(rows):
    results = []
    for group in ("primary", "grid", "interval"):
        for j in design(group):
            if j.k is None or j.size:
                continue
            r = rows[j]
            if opened(r) and "replay" not in r:
                raise ValueError("Missing loaded-position counterfactual")
            entry = dict(
                case=j.case,
                k=j.k,
                grid=j.grid,
                dt=j.dt,
                return_mm=r["return_mm"],
                first_s=r["first_s"],
                period_s=r["after_s"],
                arrested=r.get("replay"),
            )
            results.append(entry)
    return results


def numerics(rows):
    rr = list(rows.values())
    return dict(
        largest_balance_n=max(r["balance_n"] for r in rr),
        largest_overlap_mm=max(r["overlap_mm"] for r in rr),
        largest_support_error_nmm=max(r["support_error_nmm"] for r in rr),
        max_l1_work_fraction=max(r["l1_error_nmm"] / r["work_nmm"] for r in rr),
        sum_retries=sum(r["retries"] for r in rr),
        runs_with_limited_joints=sum(r["limited_s"] > 0 for r in rr),
    )


def compact(rows):
    """One array per attempt. Keep individual branch readings for paired reanalysis."""
    main = (
        "outcome",
        "time_s",
        "first_s",
        "opened_mm2",
        "deepest_mm",
        "max_time_s",
        "max_push_mm",
        "limited_s",
        "declaration_mm",
        "peak_n",
        "surface_error_mm",
        "worst_read_error_mm",
        "balance_n",
        "overlap_mm",
        "support_error_nmm",
        "l1_error_nmm",
        "work_nmm",
        "retries",
        "return_mm",
        "after_s",
    )
    tail = (
        "peak_mm",
        "peak_n",
        "stopped_mm",
        "stopped_n",
        "stopped_s",
        "peak_time_s",
        "limited_s",
        "after_settling_n",
        "first_dura_s",
        "raised_mm",
    )
    out = []
    for j, r in rows.items():
        values = [
            *asdict(j).values(),
            *(r[k] for k in main),
            *r["gaps_s"],
            r.get("max_follow_error_mm"),
        ]
        for act in ACTIONS:
            values.extend((r[act][k] if act in r else None) for k in tail)
        out.append(values)
    columns = [
        *asdict(next(iter(rows))),
        *main,
        "first_dura_s",
        "first_ligament_s",
        "max_follow_error_mm",
        *(f"{a}.{k}" for a in ACTIONS for k in tail),
    ]
    return columns, out


def report(folder, checks):
    groups = {group: list(design(group)) for group in GROUPS}
    raw = load(folder, (j for group in groups.values() for j in group))
    starts = {}
    for j in groups["primary"]:
        if opened(raw[j]):
            starts[j] = json.loads(
                (folder / "first" / (label(j) + ".json")).read_text()
            )
    columns, values = compact(raw)
    early = ["first_s", "opened_mm2", "deepest_mm"]
    measures = ["peak_mm", "peak_n", "stopped_n", "stopped_mm", "raised_mm"]
    first_columns = ["trial", *early, *(f"{a}.{k}" for a in ACTIONS for k in measures)]
    first_rows = [
        [
            i,
            *(starts[j][x] for x in early),
            *(starts[j][a][x] for a in ACTIONS for x in measures),
        ]
        for i, j in enumerate(raw)
        if j in starts
    ]
    numeric = {
        group: resolution(raw, groups[group])
        for group in ("grid", "interval", "marker_grid")
    }
    return dict(
        format="lamina-breath/1",
        task_source="l4-laminotomy/2",
        practice=list(CASES),
        units={
            "size": "mm peak-to-peak",
            "phase": "eighths of a cycle",
            "k": "N/mm or null for rigid support",
            "delay": "s or null for no tracking",
            "grid": "cells/mm",
            "dt": "s",
        },
        period_s=5,
        rise_fraction=1 / 3,
        marker_hz=30,
        controller="relative-feed/1",
        marker_limit_mm_s=5,
        overall_limit_mm_s=7,
        reference_gaps_mm=[DURA, LIGAMENT],
        summaries="Counts use unrounded readings. Spread is sample SD over runs.",
        groups={g: len(ids) for g, ids in groups.items()},
        check=json.loads(checks.read_text()),
        numerics=numerics(raw),
        baseline=untracked(raw, starts),
        withdrawal=withdrawal_report(folder, raw),
        instant_rows_zero_based=dict(columns=first_columns, rows=first_rows),
        tracking=tracking(raw),
        paired_tracking=paired_tracking(raw),
        refinement=numeric,
        recoil=recoil(raw),
        columns=columns,
        rows=values,
    )


def serialize(value):
    """Short decimals for the downloadable JSON, one record per line."""

    # In particular, keep the two post-opening tables on the same side of
    # each geometric threshold as the approach. Below-threshold values can
    # otherwise round up to a contact when a reader recomputes the counts.
    limits = (*value["reference_gaps_mm"], PLAN.need_mm2)

    def trim(x):
        if isinstance(x, float):
            if any(abs(x - gap) < 1.0e-7 for gap in limits):
                return x
            return float(f"{x:.9g}")
        if isinstance(x, dict):
            return {k: trim(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [trim(v) for v in x]
        return x

    def encode(x):
        return json.dumps(x, allow_nan=False, separators=(",", ":"))

    def block(x, pad=""):
        inner = pad + "  "
        if isinstance(x, dict) and any(isinstance(v, (list, dict)) for v in x.values()):
            parts = [inner + encode(k) + ": " + block(v, inner) for k, v in x.items()]
            return "{\n" + ",\n".join(parts) + "\n" + pad + "}"
        if isinstance(x, list) and x and isinstance(x[0], (dict, list)):
            parts = [inner + block(v, inner) for v in x]
            return "[\n" + ",\n".join(parts) + "\n" + pad + "]"
        return encode(x)

    return block(trim(value)) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = report(args.folder, args.checks)
    args.output.write_text(serialize(data))
    print(len(data["rows"]), "complete runs")


if __name__ == "__main__":
    main()
