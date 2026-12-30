"""The declared comparison keeps failures, directions and controls separate."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.research import vector_plan as plan


class Study(TestCase):
    def test_matrix_and_independent_groups(self):
        controls = [p for p in plan.paths() if p.location == "centre"]
        cases = [p for p in plan.paths() if p.location != "centre"]
        self.assertEqual((len(set(controls)), len(set(cases))), (16, 84))
        self.assertEqual(plan.DEPTHS, (0.05, 0.1, 0.25, 0.5, 1.0, 2.0))
        self.assertEqual(len([p for p in cases if p.unit[2] == 0]), 48)
        self.assertEqual(plan.FORCE_FRACTION, 0.1)
        self.assertEqual(plan.MOTION_MM, 0.1)
        for p in plan.paths():
            self.assertAlmostEqual(np.linalg.norm(p.unit), 1.0)

    def test_late_pass_cannot_extend_the_first_range(self):
        from scripts.research.vector_study import passes, extent

        fine = dict(force_fraction=0.1, top_mm=0.1, return_mm=0.1, min_linear_j=1.0)
        self.assertTrue(passes(fine))
        for k in ("force_fraction", "top_mm", "return_mm", "min_linear_j"):
            miss = dict(fine)
            miss[k] = 0.101 if k != "min_linear_j" else 0.0
            self.assertFalse(passes(miss))
            self.assertEqual(extent([fine, miss, fine, fine, fine, fine]), 0.05)
        self.assertEqual(extent([{"failure": "no equilibrium"}] * 6), 0.0)
        with self.assertRaises(ValueError):
            extent([fine])

    def test_reference_failure_preserves_denominators_and_linear_inversions(self):
        from scripts.research.vector_study import Fixture, measure

        f = Fixture("nerve")
        with patch(
            "scripts.research.vector_reference.Constraint.trace",
            side_effect=ArithmeticError("explicit failure"),
        ):
            p = plan.Path("nerve", "right", "oblique")
            r = measure(f, p)
        self.assertEqual(len(r["rows"]), 6)
        for d, a in zip(plan.DEPTHS, r["rows"], strict=True):
            self.assertEqual(a["mm"], d)
            self.assertIn("explicit failure", a["failure"])
            self.assertTrue(np.isfinite(a["min_linear_j"]))
            self.assertFalse(a["pass"])
        self.assertEqual(r["through_mm"], 0)

    def test_eccentric_path_balances_and_vector_error_is_norm_of_difference(self):
        from scripts.research.vector_study import Fixture, measure

        f = Fixture("nerve")
        row = measure(f, plan.Path("nerve", "right", "east"))["rows"][0]
        self.assertNotIn("failure", row)
        self.assertLess(row["residual_n"], 1e-8)
        self.assertLess(row["constraint_mm"], 1e-9)
        self.assertGreater(row["min_j"], 0)
        ref = np.array(row["ref_n"])
        pred = np.array(row["linear_n"])
        self.assertAlmostEqual(
            row["force_fraction"], np.linalg.norm(pred - ref) / np.linalg.norm(ref)
        )
        self.assertAlmostEqual(row["energy_linear_n_mm"], 0.5 * row["mm"] * pred[0])
        self.assertGreater(row["energy_reference_n_mm"], 0)

    def test_published_cases_are_complete_and_include_individual_errors(self):
        from pathlib import Path
        import json
        from scripts.research.vector_study import audit

        folder = Path(__file__).resolve().parents[1] / "benchmarks"
        cases = json.loads((folder / "vector-check.json").read_text())["cases"]
        audit(cases)
        for block in cases:
            self.assertEqual(len(block["rows"]), 6)
            self.assertGreater(block["area_mm2"], 0.0)
        with self.assertRaises(ValueError):
            audit(cases[:-1])
        cases[1]["rows"][0]["force_fraction"] += 0.01
        with self.assertRaises(ValueError):
            audit(cases)
