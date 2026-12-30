"""Integrity checks for the shared, synthetic suction-window observations."""

from copy import deepcopy
from pathlib import Path
import json
from unittest import TestCase

from scripts.research.suction_window_study import (
    SCHEMA,
    END,
    ON,
    OFF,
    SEED_ML,
    design,
    audit,
    paired,
)
from drillbench.studio.suction_window import TASK, ENGINE


class Archive(TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[1] / "benchmarks" / "suction-window.json"
        )
        cls.data = json.loads(path.read_text())
        cls.rows = cls.data["records"]

    def test_all_triples_keep_the_reference_motion_and_balance(self):
        a = self.data
        self.assertEqual((a["schema"], a["engine"], a["task"]), (SCHEMA, ENGINE, TASK))
        self.assertEqual(
            (a["duration_us"], a["open_us"], a["close_us"], a["seed_ml"]),
            (END, ON, OFF, SEED_ML),
        )
        self.assertEqual(len(self.rows), 48)
        paired(self.rows)
        for case, item in zip(design(), self.rows, strict=True):
            audit(case, item)

    def test_refining_only_the_water_grid_keeps_the_mechanical_state(self):
        rows = {r["label"]: r for r in self.rows}
        from dataclasses import replace

        for c in design():
            if c.n != 3:
                continue
            x = rows[c.label]
            y = rows[replace(c, n=6).label]
            self.assertNotEqual(x["geometry"], y["geometry"])
            self.assertNotEqual(x["seed_cells"], y["seed_cells"])
            self.assertEqual(
                x["diagnostics"]["uptake_ml"], y["diagnostics"]["uptake_ml"]
            )
            for k in ["contact_s", "events", "pressure_mmhg"]:
                self.assertEqual(x["summary"][k], y["summary"][k])
            for k in [
                "impulse_mn_s",
                "opening_min",
                "gap_min_mm",
                "first_contact_ms",
                "nodal_mm",
            ]:
                self.assertEqual(x["diagnostics"][k], y["diagnostics"][k])

    def test_repeated_on_an_independent_process(self):
        comparisons = self.data["repeat"]
        repeated = set()
        rows = {r["label"]: r for r in self.rows}
        for r in comparisons:
            t = deepcopy(rows[r["label"]])
            repeated.add((t["case"]["tissue"], t["case"]["n"], t["case"]["dt_us"]))
            # Elapsed times differ and are not a correctness test.
            del t["wall_s"]
            s = deepcopy(r)
            self.assertGreater(s.pop("wall_s"), 0.0)
            self.assertEqual(s, t)
        self.assertEqual(len(comparisons), 4)
        self.assertEqual(
            repeated,
            {
                ("dura", 3, 250),
                ("nerve", 3, 125),
                ("ligament", 6, 125),
                ("muscle", 6, 250),
            },
        )

    def test_a_changed_grid_field_fails_even_at_identical_reported_rates(self):
        from scripts.research.window_repeat import compare

        original = {k: v for k, v in self.data.items() if k != "repeat"}
        other = {r["label"]: deepcopy(r) for r in self.data["repeat"]}
        self.assertEqual(compare(original, other), self.data)
        other["nerve-free-3-125"]["field_digest"] = "changed"
        self.assertRaises(ValueError, compare, original, other)
