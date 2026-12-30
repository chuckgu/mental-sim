"""Analytic controls independent of the moving experiment."""

import math
import unittest

import numpy as np

from drillbench.studio import saline as s


class SalineTests(unittest.TestCase):
    def test_buoyant_weight_balances_drag(self):
        for diameter, expected in zip(
            (0.015, 0.055, 0.125, 0.420), (0.12, 1.6, 7.4, 45.0)
        ):
            v = s.terminal_mm_s(diameter)
            self.assertAlmostEqual(v, expected, delta=0.02 * expected)
            re = 1005 * (diameter * 1.0e-3) * (v * 1.0e-3) / 0.001
            drag = 0.5 * 1005 * (v * 1.0e-3) ** 2 * 24 / re * (1 + 0.15 * re**0.687)
            pressure = (2000 - 1005) * 9.81 * diameter * 1.0e-3 * 2 / 3
            self.assertAlmostEqual(drag, pressure, places=10)
        self.assertLess(s.terminal_mm_s(0.100, 980), 0)
        self.assertGreater(s.terminal_mm_s(0.100, 1030), 0)
        self.assertEqual(s.terminal_mm_s(0.100, 1005), 0)

    def test_capture_reach(self):
        for d, wall in ((0.125, 6.55), (0.42, 2.66)):
            a = s.reach_mm(120, d, wall=True)
            self.assertAlmostEqual(a, wall, delta=0.01)
            self.assertAlmostEqual(s.reach_mm(120, d, wall=False), a / math.sqrt(2))

    def test_continuous_source_and_pure_flush(self):
        q = 170 * 1000 / 60
        tau = 3700 / q
        c = s.mix(0.0, 3.6, 3700, 170, 50 * tau)
        self.assertAlmostEqual(c, 3.6 / q)
        self.assertAlmostEqual(s.mix(c, 0, 3700, 170, tau), c / math.e)
        self.assertAlmostEqual(s.mix(c, 3.6, 3700, 170, 1.0), c)
        self.assertAlmostEqual(s.mix(0.0, 3.6, 3700, 0, 10), 36 / 3700)
        # Monodisperse ideal cloud. Extinction cross-section is twice projected area.
        n = 3.6 / (math.pi * 0.02185**3 / 6)
        direct = math.exp(-n * math.pi * (0.02185 / 2) ** 2 * 2 * 10 / q)
        self.assertAlmostEqual(
            s.transmission(10, q, np.array([3.6]), np.array([0.02185])), direct
        )
        self.assertAlmostEqual(direct, 0.175, delta=0.001)

    def test_rotating_disk(self):
        self.assertAlmostEqual(s.pump_ml_min(80000, 1.65), 41.44, delta=0.01)
        self.assertEqual(s.pump_ml_min(0.0, 1.65), 0.0)
        self.assertAlmostEqual(
            s.pump_ml_min(20000, 1.65), s.pump_ml_min(80000, 1.65) / 2
        )

    def test_invalid(self):
        for fn, args in (
            (s.mix, (0.0, 1.0, 0.0, 1.0, 1.0)),
            (s.terminal_mm_s, (0.0,)),
            (s.terminal_mm_s, (np.nan,)),
            (s.pump_ml_min, (-1.0, 1.0)),
            (s.reach_mm, (-1.0, 0.1)),
        ):
            with self.assertRaises(ValueError):
                fn(*args)
