"""Time, surface sampling and penalty vary independently in the contact check."""

from unittest import TestCase
import numpy as np


class Plan(TestCase):
    def test_matched_steps_and_single_changes(self):
        from scripts.research.flex_study import design, poses

        plan = list(design())
        self.assertEqual(len(set(plan)), 16)
        for name in ["dura", "ligament"]:
            for shape in ["ball", "tube"]:
                base, q, t, k = [c for c in plan if (c.tissue, c.tool) == (name, shape)]
                self.assertEqual(q.n, base.n * 2)
                self.assertEqual(base.us, 2 * t.us)
                self.assertEqual(k.penalty, base.penalty * 2)
                self.assertEqual(base.n, t.n)
                a = list(poses(base))
                b = list(poses(t))
                self.assertEqual(len(a) * 2, len(b))
                for (s, x), (r, y) in zip(a, b[1::2], strict=True):
                    self.assertEqual(s, r)
                    np.testing.assert_allclose(x.point, y.point)
                    self.assertAlmostEqual(x.bottom, y.bottom)
                self.assertAlmostEqual(a[-1][1].bottom, a[0][1].bottom + 0.006)

    def test_duplicate_or_incomplete_pairs_raise(self):
        from scripts.research.flex_study import audit

        with self.assertRaises(ValueError):
            audit([])

    def test_mechanical_energy_is_checked_at_every_accepted_step(self):
        from pathlib import Path
        import json
        from scripts.research.flex_study import audit

        rows = json.loads(
            (
                Path(__file__).resolve().parents[1] / "benchmarks/flexion.json"
            ).read_text()
        )
        audit(rows)
        self.assertEqual(sum(r["steps"] for r in rows), 2200)
        for r in rows:
            self.assertLess(r["checked_overlap_mm"], 0.02)
            self.assertLess(r["relative_l2"], 0.02)
        rows[1]["external_n_mm"] *= 0.99
        with self.assertRaises(ValueError):
            audit(rows)
