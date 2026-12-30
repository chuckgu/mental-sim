"""Replay identical tissue poses through a moving-wall problem, without CUDA."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from drillbench.studio.flexion import Body
from drillbench.studio.flex_window import envelope
from drillbench.studio.patch_pressure import Patch
from drillbench.studio.swept import carry, project
from drillbench.studio.wet_cells import evaluate
from .flex_study import run
from .swept_plan import CENTRE, SIDE_MM, BOTTOM_MM, TOP_MM, DYE_BELOW_MM, pairs


def flat():
    return np.array(
        [[-2.5, -2.5, -6.0], [2.5, -2.5, -6.0], [2.5, 2.5, -6.0], [-2.5, 2.5, -6.0]]
    )


class Inspect:
    def __init__(self, patch, points, n):
        self.patch = patch
        self.n = n
        self.axes = tuple(
            np.linspace(a, b, round((b - a) * n) + 1)
            for a, b in zip(
                (*patch.left, BOTTOM_MM), (*patch.right, TOP_MM), strict=True
            )
        )
        self.centres = tuple((x[:-1] + x[1:]) * 0.5 for x in self.axes)
        self.water, self.mask, self.height = self.geometry(points)
        vol = self.water.volume_mm3
        self.v0 = float(vol.sum())
        # Integrate only the part below the initial dye front in cut cells.
        x, y, z = self.axes
        subz = np.r_[z[z < DYE_BELOW_MM - 1.0e-12], DYE_BELOW_MM]
        below = evaluate(patch, points, (x, y, subz)).volume_mm3
        dye = np.zeros_like(vol)
        dye[:, :, : below.shape[2]] = below
        self.dark0 = self.rest = float(dye.sum())
        self.dark = np.divide(dye, vol, out=np.zeros_like(vol), where=vol > 0.0)
        self.clear = np.where(vol > 0.0, 1.0, 0.0)
        self.out = self.intake = self.lost = 0.0
        self.cell = self.drift = self.mass = self.uniform = self.range = self.z_diff = (
            0.0
        )
        self.quiet = 0
        self.displaced = self.quiet_abs = 0.0
        self.t = 0
        self.peak = {"down": 0.0, "lateral": 0.0, "lift": 0.0}
        self.frames = 0

    def geometry(self, points):
        a, b = self.patch.heights(points)
        if not BOTTOM_MM < a <= b < TOP_MM:
            raise ValueError("Sheet leaves the projected fluid domain")
        w = evaluate(self.patch, points, self.axes)
        x, y, z = self.centres
        top = envelope(points, self.patch.f, x, y)
        if not np.isfinite(top).all():
            raise ValueError("Incomplete triangle coverage")
        return w, z < top[:, :, None] + 1.0e-6, self.patch.integrate(points).height_mm3

    def observe(self, tick, points):
        if tick <= self.t:
            raise ValueError("Nonincreasing tissue time")
        water, mask, h = self.geometry(points)
        move = project(self.water, water)
        dye = carry(move, self.dark, inflow=0.0)
        clear = carry(move, self.clear, inflow=1.0)
        self.lost += dye.out_mm3
        self.out += move.out_mm3
        self.intake += move.in_mm3
        self.rest = dye.left_mm3
        self.cell = max(self.cell, float(abs(move.residual_mm3()).sum()))
        self.z_diff = max(
            self.z_diff, abs(move.out_mm3 - move.in_mm3 - (h - self.height))
        )
        self.drift = max(
            self.drift,
            abs(float(water.volume_mm3.sum()) - self.v0 + self.out - self.intake),
        )
        self.mass = max(
            self.mass, abs(dye.error_mm3), abs(self.rest + self.lost - self.dark0)
        )
        self.uniform = max(
            self.uniform, float(abs(clear.c[water.volume_mm3 > 0.0] - 1.0).max())
        )
        self.range = max(self.range, float(-dye.c.min()), float(dye.c.max() - 1.0))
        phase = "down" if tick <= 80000 else "lateral" if tick <= 140000 else "lift"
        rate = (move.out_mm3 - move.in_mm3) * 1.0e6 / (tick - self.t)
        self.peak[phase] = max(self.peak[phase], abs(rate))
        delta = abs(self.height - h)
        if delta > 1.0e-12 and np.array_equal(mask, self.mask):
            self.quiet += 1
            self.quiet_abs += delta
        self.displaced += delta
        self.clear, self.dark = clear.c, dye.c
        self.water, self.mask, self.height = water, mask, h
        self.t = tick
        self.frames += 1

    def summary(self):
        volume = max(self.cell, self.drift, self.z_diff) / self.v0
        return dict(
            n=self.n,
            steps=self.frames,
            initial_water_mm3=self.v0,
            initial_dye_mm3=self.dark0,
            out_mm3=self.out,
            in_mm3=self.intake,
            dye_left_mm3=self.rest,
            dye_out_mm3=self.lost,
            dye_fraction=self.lost / self.dark0,
            quiet=self.quiet,
            quiet_abs_mm3=self.quiet_abs,
            abs_mm3=self.displaced,
            peak_abs_mm3_s=self.peak,
            cell_mm3=self.cell,
            drift_mm3=self.drift,
            height_residual_mm3=self.z_diff,
            dye_error_mm3=self.mass,
            uniform_error=self.uniform,
            excess=self.range,
            balanced=max(volume, self.mass / self.dark0, self.uniform) <= 1.0e-6
            and self.range <= 1.0e-12,
        )


def attempt(sensors, when, points, fail):
    for probe in sensors:
        if probe.n not in fail:
            try:
                probe.observe(when, points)
            except (ArithmeticError, ValueError) as exc:
                fail[probe.n] = dict(us=when, error=str(exc))


def assay(c, grids, prior):
    body = Body(c.tissue, 6.0, subdivisions=c.n, penalty=c.penalty)
    patch = Patch(body.skin.faces, CENTRE, SIDE_MM)
    probes = [Inspect(patch, body.rest, n) for n in grids]
    failed = {}
    r, _, _ = run(c, body=body, inspect=lambda t, b: attempt(probes, t, b.x, failed))
    if any(value != prior[k] for k, value in r.items() if k != "wall_s"):
        raise ArithmeticError("Change in matched mechanical solution")
    return dict(
        case=asdict(c),
        water=[dict(p.summary(), failure=failed.get(p.n)) for p in probes],
    )


def controls():
    patch = Patch([[0, 1, 2], [0, 2, 3]], CENTRE, SIDE_MM)
    rows = []
    for us in (2000, 1000):
        for n in (3, 6):
            p = Inspect(patch, flat(), n)
            for t in range(us, 80001, us):
                p.observe(t, flat() + [0.0, 0.0, 0.2 * t / 80000])
            rows.append(dict(us=us, **p.summary()))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks/flexion.json").read_text()
    )
    records = []
    for c, grids in pairs():
        (match,) = [r for r in prior if r["case"] == asdict(c)]
        row = assay(c, grids, match)
        records.append(row)
        print(c, [v["failure"] or v["steps"] for v in row["water"]], flush=True)
    raw = dict(records=records, flat=controls())
    args.out.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
