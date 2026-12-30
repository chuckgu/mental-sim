"""Force by depth when single struts are cut, against an even mixture.

Every row is one complete pass through the synthetic lamina. The loads are those
of the simulated arm, never a measurement. See MILLING-2.md.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
import os

import numpy as np

from drillbench.studio.cut import Layer
from drillbench.studio.fluted import FLUTED, SPACED
from drillbench.studio.lamina import TOP, Experiment, Lamina
from drillbench.studio.sweep import simulate

FRACTIONS = (0.13, 0.24, 0.35)
PLACES = 8
WINDOW_S = 0.05  # loads are averaged over this before their spread is taken


def plan():
    """(law, piece of the net or None, share of bone, stroke, cells per mm)"""
    rows = list(product((FLUTED, SPACED), (None, 0), (0.24,), (0.0, 3.0), (3, 6)))
    rows += product((SPACED,), range(PLACES), FRACTIONS, (3.0,), (3,))
    rows += product((SPACED,), range(4), (0.24,), (3.0,), (6,))
    return list(dict.fromkeys(rows))


def sideways(s, stroke):
    """Samples that count: the whole descent of a narrow entry, else the sweeps."""
    return (s["removed_mm3"] > 0) & ((s["phase"] == "sweep") if stroke else True)


def by_pass(trial, stroke):
    s = trial.samples
    out = []
    for k in np.unique(s["pass_no"]):
        q = s[sideways(s, stroke) & (s["pass_no"] == k)]
        n = round(WINDOW_S / trial.world.dt)
        if len(q) < 4 * n:
            continue
        load = np.convolve(q["load_n"], np.ones(n) / n, "valid")
        cut = q["layer_mm3"].sum(axis=0)
        out.append(
            dict(
                floor_mm=float(np.mean(TOP[2] + 1.65 - q["tip_mm"][:, 2])),
                dense=float(cut[Layer.CORTEX] / cut.sum()),
                spongy=float(cut[Layer.TRABECULAR] / cut.sum()),
                mean_n=float(q["load_n"].mean()),
                spread_n=float(load.std()),
                low_n=float(load.min()),
                high_n=float(load.max()),
                torque_n_mm=float(1000.0 * q["torque_nm"].mean()),
            )
        )
    return out


def run(row):
    law, net, fraction, stroke, cells = row
    case = Experiment(
        lamina=Lamina(net=net, fraction=fraction), fluted_law=law, width=stroke
    )
    trial = simulate(case, h=1 / cells, capture=False)
    passes = by_pass(trial, stroke)
    dense = max(p["mean_n"] for p in passes if p["dense"] > 0.8)
    soft = [p for p in passes if p["spongy"] > 0.95]
    s = trial.summary
    return dict(
        law=law,
        net=net,
        fraction=fraction,
        stroke_mm=stroke,
        cells_per_mm=cells,
        passes=passes,
        dense_n=dense,
        spongy_n=float(np.mean([p["mean_n"] for p in soft])),
        spongy_over_dense=float(np.mean([p["mean_n"] for p in soft])) / dense,
        spongy_spread_n=float(np.mean([p["spread_n"] for p in soft])),
        **{
            k: s[k]
            for k in (
                "engine",
                "path_complete",
                "removed_mm3",
                "mineral_mm3",
                "peak_force_n",
                "alarm_n",
                "alarm_s",
                "slowed_s",
                "jump_mm",
                "volume_error_mm3",
                "work_error_j",
            )
        },
    )


def difference(rows, law, net, stroke):
    """Largest change of a pass mean when the cells are halved, and of the bone."""
    pick = {
        r["cells_per_mm"]: r
        for r in rows
        if (r["law"], r["net"], r["stroke_mm"], r["fraction"])
        == (law, net, stroke, 0.24)
    }
    a, b = pick[3], pick[6]
    loads = [
        p["mean_n"] / q["mean_n"] - 1.0
        for p, q in zip(a["passes"], b["passes"], strict=True)
    ]
    return dict(
        law=law,
        net=net,
        stroke_mm=stroke,
        load_pct=100.0 * max(map(abs, loads)),
        mineral_pct=100.0 * abs(a["mineral_mm3"] / b["mineral_mm3"] - 1.0),
    )


def hush():
    """Warp greets on standard output, which is the result here."""
    os.dup2(2, 1)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    spawn = get_context("spawn")
    with ProcessPoolExecutor(
        args.workers, mp_context=spawn, initializer=hush
    ) as pool:
        rows = list(pool.map(run, plan()))
    grids = [
        difference(rows, law, net, stroke)
        for law, net, stroke in product((FLUTED, SPACED), (None, 0), (0.0, 3.0))
    ]
    grids += [difference(rows, SPACED, net, 3.0) for net in range(1, 4)]
    out = dict(study="lamina-net/1", window_s=WINDOW_S, rows=rows, halving=grids)
    print(json.dumps(out, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
