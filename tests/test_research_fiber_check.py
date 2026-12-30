"""Study bookkeeping must retain failed and late trials instead of dropping them."""

from unittest import TestCase
from dataclasses import asdict
import json
from pathlib import Path


class Checks(TestCase):
    def test_insufficient_accuracy_is_an_outcome(self):
        from scripts.research.fiber_check import issues, compare
        from scripts.research.fiber_plan import design

        plan = list(design())
        source = Path(__file__).resolve().parents[1] / "benchmarks" / "flexion.json"
        control = json.loads(source.read_text())[8]
        self.assertEqual(issues(control), [])
        for name, x in [
            ("sum_abs_residual_n_mm", 1.0),
            ("min_j", -1.0),
            ("max_residual_n", 1.0e-5),
            ("steps", 99),
        ]:
            self.assertTrue(issues(dict(control, **{name: x})))
        with self.assertRaises(ValueError):
            compare([])
        rows = [
            (dict(case=asdict(c), failed_step=7, issues=["unresolved"]), None, None)
            for c in plan
        ]
        result = compare(rows)
        self.assertEqual([r["case"] for r in result], list(map(asdict, plan)))
        self.assertTrue(all(r["failed_step"] == 7 for r in result))
        self.assertTrue(all(r["issues"] for r in result))

    def test_force_difference_is_from_paired_vectors(self):
        from scripts.research.fiber_check import deltas
        import numpy as np

        x = np.zeros((2, 3, 3))
        a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        m = deltas(a, x, -a, x)
        self.assertEqual(m["force_change_n"], 2.0)
        self.assertEqual(m["surface_change_mm"], 0.0)
        self.assertEqual(m["relative_l2"], 2.0)
