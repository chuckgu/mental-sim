"""Reconstruct the pressure series and measure wetted volume using both physical grids."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from drillbench.studio.wet_cells import evaluate, faces_in
from drillbench.studio.flex_window import Deep
from .pressure_patch import series, design


class Measure:
    def __init__(self):
        self.initial = {}
        self.rows = {}

    def __call__(self, window, patch, state, pressure):
        if pressure in self.rows:
            raise ValueError("Repeated pressure stage")
        out = self.rows[pressure] = {}
        ref = patch.integrate(state.x).gradient.sum(0)
        for n in (3, 6):
            if n not in self.initial:
                axes = faces_in(Deep(1 / n), patch)
                self.initial[n] = evaluate(patch, window.body.rest, axes)
            zero = self.initial[n]
            water = evaluate(patch, state.x, zero.faces_mm)
            cap = np.prod(
                np.meshgrid(*(np.diff(a) for a in zero.faces_mm), indexing="ij"), axis=0
            )
            partial = (water.volume_mm3 > 1.0e-12) & (water.volume_mm3 < cap - 1.0e-12)
            difference = float(np.sum(water.volume_mm3 - zero.volume_mm3))
            out[str(n)] = dict(
                extra_mm3=difference,
                partial=int(partial.sum()),
                outside_mm3=state.extra_mm3 - difference,
                residual_mm2=float(np.linalg.norm(water.closure_mm2() - ref)),
                shared_mm2=water.mismatch_mm2,
            )


def record(c, original):
    sampled = Measure()
    actual = series(c, on_success=sampled)
    if json.loads(json.dumps(actual, allow_nan=False)) != original:
        raise RuntimeError(f"Pressure series changed for {c}")
    rows = []
    for r in original["rows"]:
        pressure = r["pressure_mmhg"]
        values = sampled.rows.pop(pressure, None)
        if (values is None) != bool(r["issue"]):
            raise ValueError("Missing or unpaired projected state")
        rows.append(dict(pressure_mmhg=pressure, issue=r["issue"], grid=values))
    if sampled.rows:
        raise ValueError("Unexpected projection")
    return dict(case=original["case"], rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = (
        Path(__file__).resolve().parents[2] / "benchmarks" / "pressure-patch.json"
    )
    result = []
    for c, old in zip(design(), json.loads(original.read_text()), strict=True):
        result.append(record(c, old))
        print(len(result), c, flush=True)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
