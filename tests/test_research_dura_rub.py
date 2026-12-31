"""Temperature checks for the CPU slab formula. No thermal simulations."""

import math
import unittest
import numpy as np


class Slab(unittest.TestCase):
    def test_zero_and_steady_limits_at_either_back_boundary(self):
        from drillbench.studio.dura_rub import resistance, K, L

        for h in (10.0, 518.0, 3103.0, 6235.0):
            for back in (False, True):
                self.assertEqual(resistance(0, h, back), 0.0)
                self.assertAlmostEqual(
                    resistance(1.0e5, h, back), 1 / (h + back * K / L), places=11
                )

    def test_heat_flux_short_time_and_continuity(self):
        from drillbench.studio.dura_rub import resistance, K, L, ALPHA

        t = 1e-7
        ref = 2 * math.sqrt(t * ALPHA / math.pi) / K
        self.assertAlmostEqual(resistance(t, 10, False) / ref, 1.0, delta=1e-4)
        at = 0.02 * L**2 / ALPHA
        for h in (10.0, 518.0, 3103.0, 6235.0):
            for back in (False, True):
                self.assertAlmostEqual(
                    resistance(at, h, back) / resistance(at * (1 + 1e-10), h, back),
                    1.0,
                    delta=1.0e-8,
                )

    def test_inversion_distinguishes_steady_state_below_marker(self):
        from drillbench.studio.dura_rub import time43, threshold_flux, K, L

        for h in (10.0, 3103.0):
            for back in (False, True):
                self.assertIsNone(time43(0.0, h, back))
                critical = h * 18 + back * 6 * K / L
                self.assertIsNone(time43(0.999 * critical, h, back))
                self.assertIsNone(time43(critical, h, back))
                for t in (1e-5, 0.001, 0.03, 0.1, 1.0):
                    self.assertAlmostEqual(
                        time43(threshold_flux(t, h, back), h, back), t, places=8
                    )
        with self.assertRaises(ValueError):
            time43(-1.0, 10.0)

    def test_positive_heat_load_raises_temperature_monotonically(self):
        from drillbench.studio.dura_rub import resistance

        for h in (10.0, 3103.0):
            for back in (False, True):
                curve = [resistance(t, h, back) for t in np.geomspace(1e-7, 100.0, 100)]
                self.assertTrue(np.all(np.diff(curve) >= -1e-14))
