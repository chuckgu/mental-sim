"""Where should the suction be when the saline comes from the endoscope?

The same narrow cut and its powder, washed with the saline entering through the
side wall of the older tasks or around the lens, and with the suction shut, at
the portal, beside the groove or inside it. No blood. Every condition runs eight
times, a millisecond apart, because the wash depends on when the cut meets the
clock of the water.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio import bleed
from drillbench.studio.bleed import GREEN, Control, Lesion
from drillbench.studio.cannula import PORTAL
from drillbench.studio.lavage import DEFAULT_ACCESS
from drillbench.studio.sheath import from_lens
from drillbench.studio.wet import Experiment, irrigate

INLETS = "side", "lens"
SUCTION = "none", "portal", "beside", "inside"
BESIDE = (3.0, 0.0, 0.8)
VACUUM = -80.0
SHIFTS = tuple(range(8))  # ms
NAMES = dict(
    side="옆벽",
    lens="렌즈 둘레",
    none="잠금",
    portal="포털",
    beside="홈 옆",
    inside="홈 옆, 나중에 홈 안",
)
CLEAR = 0.9  # of the light from the floor
CUTS = 1.0e-3  # mm3 in 0.1 s


def command(suction):
    """What the tube does at every decision."""
    if suction == "none":
        return lambda o: Control(mouth_mm=PORTAL)
    plan = bleed.Program("narrow", VACUUM, False)

    def act(o):
        fixed = dict(portal=PORTAL, beside=BESIDE).get(suction)
        mouth = fixed or plan.goal(o.time_s)
        return Control(mouth_mm=mouth, valve=True, vacuum_mmhg=VACUUM)

    return act


def label(inlet, suction, shift, cells):
    return f"{inlet}-{suction}-{shift}" + ("" if cells == 3 else f"-n{cells}")


def trial(folder, inlet, suction, shift, cells=3):
    path = folder / f"{label(inlet, suction, shift, cells)}.json"
    if path.is_file():
        return
    tape = irrigate(Experiment(width=0.0), capture=False)
    fine = {} if cells == 3 else dict(step_s=0.0005, coupling_s=0.0005)
    s = bleed.Entry(
        tape,
        lesion=Lesion(0.0, k=0.0, vein=False),
        resolution=replace(
            DEFAULT_ACCESS, pitch=1 / cells, offset_s=1.0e-3 * shift or None, **fine
        ),
        jet=from_lens() if inlet == "lens" else None,
    )
    act, b, rows = command(suction), s.bath, []
    while not s.done:
        s.step(act(s.observe()))
        floor, r = s.reading.floor, b.last_flow
        rows.append(
            dict(
                time_s=b.time_s,
                removed_mm3=float(b.progress[b.tick()]),
                field=s.reading.field.combined[GREEN],
                floor=floor.combined[GREEN] if floor else None,
                pressure_mmhg=b.fluid.pressure,
                flow_ml_min=[r.inlet, r.outlet, r.suction],
            )
        )
    if b.failure:
        raise RuntimeError(f"{path.stem}: {b.failure}")
    body = dict(rows=rows, mineral_mm3=b.report()["mineral_mm3"])
    part = path.with_suffix(".part")
    part.write_text(json.dumps(body, allow_nan=False) + "\n")
    part.replace(path)


def measure(body):
    """View while the burr cuts, how the floor comes back, where the powder went."""
    rows = body["rows"]
    bone = np.diff([0.0, *(r["removed_mm3"] for r in rows)])
    wash = [r for r in rows if r["floor"] is not None]
    seen = [r["time_s"] - wash[0]["time_s"] for r in wash if r["floor"] >= CLEAR]
    cutting = [r["field"] for r, v in zip(rows, bone) if v > CUTS]
    m = body["mineral_mm3"]
    return dict(
        view_cutting=float(np.mean(cutting)),
        clear_after_s=round(seen[0], 1) if seen else None,
        floor_end=wash[-1]["floor"],
        aspirated=m["aspirated"] / m["released"],
        exited=m["exited"] / m["released"],
        left=(m["deposited"] + m["suspended"]) / m["released"],
        inflow_ml_min=rows[-1]["flow_ml_min"][0],
        pressure_mmhg=rows[-1]["pressure_mmhg"],
    )


def collect(folder, cells=3, shifts=SHIFTS):
    def read(*condition):
        path = folder / f"{label(*condition, cells)}.json"
        return measure(json.loads(path.read_text()))

    return [
        dict(inlet=i, suction=s, runs=[read(i, s, k) for k in shifts])
        for i, s in product(INLETS, SUCTION)
    ]


def markdown(table):
    def cell(values, digits=0, scale=1.0):
        v = scale * np.array(values, float)
        spread = f"±{v.std(ddof=1):.{digits}f}" if len(v) > 1 else ""
        return f"{v.mean():.{digits}f}{spread}"

    out = [
        "|식염수 입구|흡인관|깎는 동안 시야 %|바닥이 90 % 보이기까지 s"
        "|끝에 보이는 바닥 %|관으로 간 가루 %|물과 함께 나간 가루 %|남은 가루 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        runs = row["runs"]
        times = [r["clear_after_s"] for r in runs if r["clear_after_s"] is not None]
        late = len(runs) - len(times)
        when = cell(times, 1) if times else ""
        if late:
            when += f" ({late}회는 못 미침)" if when else "못 미침"
        went = [
            cell([r[k] for r in runs], 0, 100) for k in ("aspirated", "exited", "left")
        ]
        out.append(
            f"|{NAMES[row['inlet']]}|{NAMES[row['suction']]}"
            f"|{cell([r['view_cutting'] for r in runs], 1, 100)}|{when}"
            f"|{cell([r['floor_end'] for r in runs], 1, 100)}|{'|'.join(went)}|"
        )
    return "\n".join(out)


def grids(coarse, fine):
    """The same conditions on a grid with half the spacing. The means of both."""
    out = [
        "|식염수 입구|흡인관|깎는 동안 시야 %: 1/3 mm|1/6 mm"
        "|끝에 보이는 바닥 %: 1/3 mm|1/6 mm|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for pair in zip(coarse, fine, strict=True):
        (inlet, suction), other = ((r["inlet"], r["suction"]) for r in pair)
        if other != (inlet, suction):
            raise ValueError("Both grids need the same conditions in the same order")
        cells = (
            f"{100 * np.mean([r[key] for r in row['runs']]):.1f}"
            for key in ("view_cutting", "floor_end")
            for row in pair
        )
        out.append(f"|{NAMES[inlet]}|{NAMES[suction]}|{'|'.join(cells)}|")
    return "\n".join(out)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="write the table, once all runs are there")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cells", type=int, choices=(3, 6), default=3, help="per mm")
    p.add_argument("--shift", type=int, nargs="*", choices=SHIFTS, default=SHIFTS)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(trial, args.folder, inlet, suction, k, args.cells)
            for k, inlet, suction in product(args.shift, INLETS, SUCTION)
        ]
        for job in jobs:
            job.result()
    table = collect(args.folder, args.cells, args.shift)
    if args.out:
        body = dict(vacuum_mmhg=VACUUM, cells_per_mm=args.cells, conditions=table)
        args.out.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
    print(markdown(table))


if __name__ == "__main__":
    main()
