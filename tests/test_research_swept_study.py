"""Prespecified controls and conservation diagnostics for the moving patch."""

from unittest import TestCase
import numpy as np

from drillbench.studio.patch_pressure import Patch
from scripts.research.swept_plan import pairs
from scripts.research.swept_study import Inspect, flat


class Measurements(TestCase):
    def test_matched_case_set(self):
        a = list(pairs())
        self.assertEqual(len(a), 8)
        self.assertEqual(
            {(c.tissue, c.tool, c.us) for c, _ in a},
            {
                (x, t, u)
                for x in ("dura", "ligament")
                for t in ("ball", "tube")
                for u in (1000, 2000)
            },
        )
        for c, g in a:
            self.assertEqual(g, (3, 6))
            self.assertEqual(c.n, 8)

    def test_piston_below_one_cell_has_outward_and_inward_strokes(self):
        p = Patch([[0, 1, 2], [0, 2, 3]], (0.5, 0.5))
        for n in (3, 6):
            probe = Inspect(p, flat(), n)
            probe.observe(2000, flat() + [0.0, 0.0, 0.01])
            probe.observe(142000, flat())
            result = probe.summary()
            self.assertAlmostEqual(result["out_mm3"], 0.09, 12)
            self.assertAlmostEqual(result["in_mm3"], 0.09, 12)
            self.assertAlmostEqual(result["initial_dye_mm3"], 4.5, 12)
            self.assertAlmostEqual(result["quiet_abs_mm3"], 0.18, 12)
            self.assertEqual(result["quiet"], 2)
            self.assertTrue(result["balanced"])

    def test_rejects_time_reversal_and_geometry_outside_window(self):
        p = Patch([[0, 1, 2], [0, 2, 3]], (0.5, 0.5))
        with self.assertRaises(ValueError):
            Inspect(p, flat() + [0.0, 0.0, 3.0], 3)
        probe = Inspect(p, flat(), 3)
        with self.assertRaises(ValueError):
            probe.observe(0, flat())
        with self.assertRaises(ValueError):
            probe.observe(1, flat() + np.array([0.0, 0.0, -3.0]))
