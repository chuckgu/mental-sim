"""Check breakthrough across the fluted tool family on the wet task only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np

from drillbench.studio.fluted import EDGES, RATIOS
from drillbench.studio.lamina import Experiment
from drillbench.studio.wet import ENGINE, TASK, EXTRA_MM, record


def one(pair):
    z, k = pair
    tape = record(Experiment(edges=z, normal_ratio=k), capture=False)
    t = tape.trial
    g = t.world.grid
    columns = t.world.columns
    first = int(tape.unsealed[columns].min())
    opened = first <= len(t.samples)
    time = float(t.samples["time_s"][first - 1]) if opened else None
    if time != t.summary["through_s"]:
        raise RuntimeError("Fluid mask and mechanical release disagree")
    if opened and (
        np.any(~tape.solid(first - 1, fluid=True).any(axis=2) & columns)
        or not np.any(~tape.solid(first, fluid=True).any(axis=2) & columns)
    ):
        raise RuntimeError("Spurious hydraulic window")
    window = float(
        np.count_nonzero(columns & ~tape.solid(len(t.samples), fluid=True).any(axis=2))
        * g.h**2
    )
    return dict(
        z=z,
        k=k,
        through_s=time,
        jump_mm=t.summary["jump_mm"],
        alarm_s=t.summary["alarm_s"],
        removed_mm3=t.summary["removed_mm3"],
        open_area_mm2=window,
    )


def report(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, product(EDGES, RATIOS)))
    return dict(engine=ENGINE, task=TASK, extra_mm=EXTRA_MM, runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    result = report(parser.parse_args().workers)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(r["through_s"] and r["open_area_mm2"] > 0 for r in result["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
