"""Independent pulse checks from the public, synthetic heat budgets."""

import json
from pathlib import Path
from unittest import TestCase

from scripts.research.thermal_channel import plan


def read(name):
    p = Path(__file__).resolve().parents[1] / f"benchmarks/thermal_{name}.json"
    data = json.loads(p.read_text())
    assert data["protocol"] == "submerged-plate/1"
    rows = data["cases"]
    indexed = {(r["condition"], r["flow_ml_min"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate heat experiment")
    return indexed


class ThermalRecords(TestCase):
    def test_pulses_repeated_before_cooling(self):
        short = read("channel")
        long = read("cooling")
        for extended, series in ((False, short), (True, long)):
            self.assertEqual(
                series.keys(),
                {(name, args["rate"]) for name, args in plan(long=extended)},
            )
        self.assertEqual(len(short), 176)
        self.assertEqual(len(long), 16)
        for k, b in long.items():
            a = short[k]
            self.assertEqual(a["tail_s"], 0)
            self.assertEqual(b["tail_s"], 20)
            for field in a.keys() - {
                "wall_s",
                "tail_s",
                "energy",
                "omega_mm",
                "dose_mm",
                "relative",
                "water_relative",
                "substeps_max",
            }:
                self.assertEqual(a[field], b[field], (k, field))
            self.assertGreaterEqual(b["omega_mm"], a["pulse_omega_mm"])
            self.assertGreaterEqual(b["dose_mm"], a["pulse_dose_mm"])

    def test_power_and_water_recomputed_from_the_budget(self):
        for name in ("channel", "cooling"):
            for r in read(name).values():
                e = r["energy"]
                f = e["fluid"]
                pulse = r["power_w"] * r["duration_s"]
                self.assertAlmostEqual(e["tissue_j"], pulse * r["share"], places=9)
                self.assertAlmostEqual(
                    e["saline_j"], pulse * (1 - r["share"]), places=9
                )
                self.assertEqual(f["wall_j"] + f["vein_j"], 0)
                self.assertEqual(f["initial_j"], 0)
                after = e["solid_delta_j"] + sum(
                    f[k + "_j"]
                    for k in ("liquid", "storage", "portal", "aspirated", "reverse")
                )
                for field in ("solid_vapor_j", "liquid_vapor_j"):
                    self.assertGreaterEqual(e[field], r["pulse_" + field])
                    self.assertGreaterEqual(r["pulse_" + field], 0)
                    after += e[field]
                self.assertAlmostEqual(pulse, after, delta=1.0e-6 * max(1.0, pulse))
                self.assertLessEqual(
                    max(r["relative"], r["pulse_error"], r["water_relative"]), 1.0e-6
                )
                if pulse == 0:
                    self.assertEqual(r["crossing_s"], [None] * 3)
                    self.assertEqual((r["omega_mm"], r["dose_mm"]), (0, 0))
