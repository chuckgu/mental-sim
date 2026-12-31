"""Development diagnostics only. No path from these fits to the chosen policy.

Re-selecting a threshold at each noise level estimates what could be recovered
by recalibrating. Only the fixed 0.5 W fit is allowed to guide a withdrawal.
"""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .breath_study import practice_cases
from .breakthrough_fit import best, limits, scan
from .breakthrough_meter import measure, seeds
from .breakthrough_pitch import pairs, wall
from .breakthrough_score import mid
from .breakthrough_signal import WINDOWS_MS, channels
from .breakthrough_trace import label, read, references, selected
from .laminotomy_policy import ALONG


def summarize_wall(records):
    rows = [r for r in records if r is not None]
    result = dict(openings=len(rows))
    for ms in (2, *WINDOWS_MS):
        n = ms // 2

        def halves(name):
            x = np.asarray([r[name] for r in rows], float).reshape(-1, 30)
            return x[:, 15 - n : 15].mean(axis=1), x[:, 15 : 15 + n].mean(axis=1)

        f, g = halves("axial_n")
        p, q = halves("power_w")
        result[f"ms{ms}"] = dict(
            before_n=mid(f),
            after_n=mid(g),
            before_w=mid(p),
            after_w=mid(q),
            delta_n=mid(g - f),
            delta_w=mid(q - p),
            score_w=mid(q - p + 10 * (f - g)),
            unload=int(np.sum(g < f)),
            rise=int(np.sum(q > p)),
            both=int(np.sum((g < f) & (q > p))),
        )
    return result


def diagnostic(key, totals, n):
    levels = limits(key)
    i = best(totals, levels, n)
    if i is None:
        return None
    return dict(
        threshold=float(levels[i]), timely=int(totals[i, 0]), false=int(totals[i, 2])
    )


def report(folder):
    jobs = selected("develop")
    power = seeds()
    refs = references()
    cases = practice_cases()
    totals = {}
    walls = {}
    for j in jobs:
        path = folder / "develop" / (label(j) + ".npz")
        info, record = read(path, j, refs[j])
        arm = record["arm"]
        walls[j] = wall(arm, info["first_s"], cases[j.case].seed)
        for sd in (0.0, 0.25, 0.5, 1.0, 2.0):
            bank = channels(measure(arm, power[j], sd=sd), ALONG)
            table = totals.setdefault(str(sd), {})
            for mode in ("pair", "output", "axial") if sd == 0 else ("pair", "output"):
                for ms in WINDOWS_MS:
                    name = f"{mode}{ms}"
                    row = scan(
                        bank[name], limits(name), info["first_s"], info["first_dura_s"]
                    )
                    table[name] = table.get(name, 0) + row

    checks = []
    for j in pairs():
        item = json.loads((folder / "pitch" / (label(j) + ".json")).read_text())
        if item["job"] != asdict(j) or item["third"] != walls[j]:
            raise ValueError("Resolution check lost the original development trace")
        checks.append(item)
    return dict(
        format="opening-development/1",
        trials=len(jobs),
        usage="Development only. Thresholds re-fitted for each window and noise level. No marker.",
        threshold_by_sd_w={
            sd: {key: diagnostic(key, q, len(jobs)) for key, q in table.items()}
            for sd, table in totals.items()
        },
        all_third=summarize_wall(walls.values()),
        support={
            str(k): summarize_wall([r for j, r in walls.items() if j.k == k])
            for k in (None, 5.0, 9.27)
        },
        pitch={
            grid: summarize_wall([r[grid] for r in checks])
            for grid in ("third", "quarter")
        },
        window_offsets_ms=list(range(-28, 32, 2)),
        rows=checks,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    body = report(args.folder)
    with args.output.open("x") as f:
        json.dump(body, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
