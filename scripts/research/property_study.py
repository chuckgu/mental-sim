"""Matched effective-property controls before any suction ranking.

Only the original held tool /1 and a single invariant motion tape per path.
A file contains one clock phase of one arm. Do not reuse a different solver.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from drillbench.engine import wp
from drillbench.studio.bath import Resolution
from drillbench.studio.lavage import evaluate, policy
from drillbench.studio.wet import Experiment, record, REFLECTED, MIXED, TASK

PRIMARY = ("mean_T", "floor_mm3", "aspirated", "corrections")
PHASES = tuple(range(10))
PATHS = (("narrow", "beside", 0.0), ("sweep", "none", 3.0))


def one(tape, choice, n, phase, on):
    options = dict(
        reflected=True,
        hindered_n=4.48,
        outlet_mm=0.65,
        pitch=1 / n,
        offset_s=phase / 1000,
    )
    if on:
        options["feedback"] = True
    begin = perf_counter()
    run = evaluate(
        tape, lambda obs: policy(choice, obs), resolution=Resolution(**options)
    )
    s = run.summary
    m = s["mineral_mm3"]
    total = m["released"] + s["marrow_mm3"]["released"]
    digest = sha256()
    for key in (
        "time_s",
        "volume_mm3",
        "position_mm",
        "diameter_mm",
        "phase",
        "velocity_mm_s",
        "density",
    ):
        digest.update(getattr(run.source, key).tobytes())
    return dict(
        engine=s["engine"],
        task=s["task"],
        release=digest.hexdigest(),
        mean_T=s["mean_transmission"],
        floor_mm3=s["mineral_on_floor_mm3"],
        aspirated=m["aspirated"] / m["released"],
        corrections=s["packing"]["displaced_mm3"] / total,
        control_s=s["recovery_s"],
        max_flow_relative=s["max_flow_relative"],
        max_material_relative=s["max_material_relative"],
        elapsed_s=perf_counter() - begin,
    )


def phases(n):
    return PHASES if n == 3 else (0, 3, 6)


def comparison(a, b, expected=PHASES):
    if set(a) != set(expected) or set(b) != set(expected):
        raise ValueError("Incomplete paired clocks")
    if len({r["release"] for r in (*a.values(), *b.values())}) != 1:
        raise ValueError("Mismatched source")
    results = {}
    for key in PRIMARY:
        x = [a[k][key] for k in expected]
        y = [b[k][key] for k in expected]
        delta = [v - u for u, v in zip(x, y, strict=True)]
        results[key] = dict(
            off=[mean(x), stdev(x)],
            on=[mean(y), stdev(y)],
            paired=[mean(delta), stdev(delta)],
            exceeds=abs(mean(delta)) > max(stdev(x), stdev(y)),
        )
    return results


def shard(work, name, n, phase, on):
    return work / f"{name}-{n}-{phase}-{'mixture' if on else 'water'}.json"


def compare(work, grids):
    results = []
    raw = []
    for name, choice, _ in PATHS:
        for n in grids:
            data = []
            for on in (False, True):
                arm = {}
                for k in phases(n):
                    r = json.loads(shard(work, name, n, k, on).read_text())
                    if [r["path"], r["choice"], r["n"], r["phase"], r["on"]] != [
                        name,
                        choice,
                        n,
                        k,
                        on,
                    ]:
                        raise ValueError("Inconsistent property checkpoint")
                    if (
                        r["engine"] != (MIXED if on else REFLECTED)
                        or r["task"] != TASK
                        or max(r["max_flow_relative"], r["max_material_relative"])
                        > 1.0e-6
                    ):
                        raise ValueError("Incompatible solver, task or balance")
                    arm[k] = r
                    raw.append(r)
                data.append(arm)
            results.append(
                dict(
                    path=name,
                    policy=choice,
                    n=n,
                    clock_ms=phases(n),
                    decision_group=n == 3,
                    stats=comparison(*data, expected=phases(n)),
                )
            )
    large = (
        any(
            r["stats"][key]["exceeds"]
            for r in results
            if r["decision_group"]
            for key in PRIMARY
        )
        if 3 in grids
        else None
    )
    if len({(r["device"], r["warp"]) for r in raw}) != 1:
        raise ValueError("Mixed hardware or Warp builds")
    return dict(effect_exceeds_timing=large, measurements=results, trials=raw)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--grids", type=int, nargs="+", choices=(3, 6), default=[3, 6])
    p.add_argument("--mode", choices=("water", "mixture", "both"), default="both")
    p.add_argument("--phase", type=int, choices=PHASES, nargs="+", default=None)
    p.add_argument("--summarize", type=Path)
    a = p.parse_args()
    if a.summarize:
        out = compare(a.work, a.grids)
        with a.summarize.open("x") as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write("\n")
        return
    wp.init()
    a.work.mkdir(parents=True, exist_ok=True)
    tapes = {}
    for n in a.grids:
        for name, choice, width in PATHS:
            for phase in a.phase or phases(n):
                for on in (False, True):
                    mode = "mixture" if on else "water"
                    if a.mode not in (mode, "both"):
                        continue
                    dest = shard(a.work, name, n, phase, on)
                    if dest.exists():
                        continue
                    if name not in tapes:
                        tapes[name] = record(Experiment(width=width), capture=False)
                    row = one(tapes[name], choice, n, phase, on)
                    row.update(
                        path=name,
                        choice=choice,
                        n=n,
                        phase=phase,
                        on=on,
                        device=wp.get_device().name,
                        warp=wp.__version__,
                    )
                    print(name, n, phase, mode, round(row["elapsed_s"], 2), flush=True)
                    tmp = dest.with_suffix(".part")
                    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
                    tmp.replace(dest)


if __name__ == "__main__":
    main()
