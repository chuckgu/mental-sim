"""Independent check of local packet volume and the carrier connectivity."""

import argparse
import json
from pathlib import Path
from scipy.ndimage import label
import numpy as np

from drillbench.studio.cloud import ASPIRATED
from drillbench.studio.current import FREE
from drillbench.studio.lavage import Lavage, Resolution, policy
from drillbench.studio.wet import record, ENGINE, Experiment


def inspect(sim):
    b = sim.bath
    x = b.state()
    mask = x.status < ASPIRATED
    v = b.source.volume_mm3[: len(mask)][mask]
    u = b.fluid
    box = u.box
    h = box.pitch
    cell = (np.floor((x.position_mm[mask] - box.lower) / h).astype(int) + 1).T
    kind = u.kind.numpy()
    grid = kind == FREE
    components, _ = label(grid)
    main = components[1, 1, 1]
    detached = grid & (components != main)
    keys = np.ravel_multi_index(cell, grid.shape)
    concentrations = np.bincount(keys, weights=v, minlength=grid.size) / h**3
    count = detached.ravel()[keys]
    return dict(
        time_s=b.time_s,
        peak=float(concentrations.max()),
        issued_in_solid_mm3=float(v[~grid.ravel()[keys]].sum()),
        isolated_packets_mm3=float(v[count].sum()),
        isolated_water_mm3=float(detached.sum() * h**3),
        overfull_mm3=float(np.maximum(0.0, concentrations - 1.0).sum() * h**3),
    )


def report():
    tape = record(Experiment(width=0.0), capture=False)
    out = dict(engine=ENGINE)
    for key, h in (("base", 1 / 3), ("space", 1 / 6)):
        sim = Lavage(tape, resolution=Resolution(h))
        frames = out[key] = []
        while not sim.done:
            sim.step(policy("beside", sim.observe()))
            if sim.bath.elapsed_us % 500000 == 0 or sim.done:
                frames.append(inspect(sim))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    output = p.parse_args().out
    result = report()
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
