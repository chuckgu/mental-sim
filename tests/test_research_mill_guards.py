"""The lab must not report its expected layer entry as an overload."""

import unittest
import numpy as np

from drillbench.studio.fluted import EDGES, RATIOS
from drillbench.studio.lamina import Experiment, alarm_and_limit, entry_limit
from drillbench.studio.sweep import Action, Sweep, simulate


class MotionGuards(unittest.TestCase):
    def test_analytical_thresholds_cover_nominal_contact(self):
        axial, hold = entry_limit()
        self.assertGreater(axial, 3.92)
        self.assertEqual(hold, 2.0 * axial)
        for d in (0.3, 0.5, 0.75, 1.0):
            lateral, stop = alarm_and_limit(d)
            self.assertLess(lateral, axial)
            self.assertEqual(stop, 2 * lateral)

    def test_thin_pass_no_false_alert(self):
        trial = simulate(Experiment(increment=0.5, feed=2.0, rpm=60000), capture=False)
        s = trial.samples
        self.assertTrue(trial.summary["path_complete"])
        self.assertEqual(trial.summary["alarm_s"], 0.0)
        self.assertEqual(trial.summary["slowed_s"], 0.0)
        self.assertGreater(float(s["load_n"].max()), 2.25)
        self.assertEqual(len(np.unique(s["alarm_n"])), 2)
        self.assertTrue(np.all(s["alarm_n"][s["phase"] == "layer"] == entry_limit()[0]))
        np.testing.assert_array_equal(s["alarm"], s["load_n"] >= s["alarm_n"])

    def test_small_vertical_noise_does_not_bypass_lateral_alert(self):
        w = Sweep()
        lateral = Action((0, 1, -1e-8), 80000)
        self.assertEqual(w.step(lateral).alarm_n, w.lateral[0])
        self.assertEqual(w.step(Action((0, 0, -1), 80000)).alarm_n, w.axial[0])
        for _ in range(50):
            self.assertEqual(w.step(lateral).alarm_n, w.axial[0])
        self.assertEqual(w.step(lateral).alarm_n, w.lateral[0])

    def test_endpoint_matrix_and_unaffected_negative_controls(self):
        from scripts.research.guards import cases

        matrix = cases()
        self.assertEqual(len(EDGES) * len(RATIOS), 15)
        self.assertEqual(len([k for k in matrix if k.startswith("corner")]), 120)
        for key in ("forced", "locked"):
            with self.subTest(control=key):
                trial = simulate(matrix[key], capture=False)
                self.assertGreater(trial.summary["alarm_s"], 0.0)
                self.assertGreater(trial.summary["slowed_s"], 0.0)
                if key == "locked":
                    self.assertEqual(trial.summary["removed_mm3"], 0.0)
