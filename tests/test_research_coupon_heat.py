"""Heat is transported, never replaced by the empirical coupon regression."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from drillbench.studio.thermal import (
    HeatSource,
    HEAT_CAPACITY,
    DIFFUSIVITY,
    partition,
    dry_source,
)
from drillbench.studio.contact_law import ball_contact, frozen, reaction


class Heat(unittest.TestCase):
    def test_zero_and_energy_accounting(self):
        s = HeatSource(0.0, 0.5, 0.5, 1.0)
        self.assertTrue(np.all(s.rise([0, 1, 2], 0.1) == 0))
        self.assertEqual(partition(1.0, 0.1, 2000.0), (0.9, 0.0))
        # With 10 mm² the surface demand is 860 J/m² x 1e-5 m².
        self.assertAlmostEqual(partition(1.0, 0.1, 10.0)[0], 860.0 * 1e-5)
        self.assertAlmostEqual(partition(1.0, 0.1, 10.0)[1], 0.9 - 860.0 * 1e-5)
        self.assertEqual(partition(1.0, 0.1, 0.0), (0.0, 0.9))
        p = ball_contact(2, 0.2, 1.0, 40000, 4)
        law = frozen("size:bite")
        r = reaction(p, law)
        src, energy = dry_source(p, law)
        self.assertAlmostEqual(
            r.drive_w + r.feed_w,
            energy["heat_j"] + energy["kinetic_j"] + energy["fracture_j"],
        )
        self.assertAlmostEqual(src.watts, energy["heat_j"] * 0.15)
        self.assertGreater(energy["heat_j"], 0)
        with self.assertRaises(ValueError):
            partition(1.0, 2.0, 1.0)

    def test_stationary_half_space_against_independent_time_integral(self):
        # Gaussian spot, constant power beginning at time zero.
        s = HeatSource(0.4, 0.5, 0.5, 0.0)

        def impulse(t):
            a = 2 * DIFFUSIVITY * t
            return (
                (2 * 0.4 / HEAT_CAPACITY)
                * math.exp(-(0.1**2) / (2 * a))
                / ((2 * math.pi) ** 1.5 * math.sqrt(a) * (0.5**2 + a))
            )

        for t in (0.01, 1.0, 12.0):
            target = quad(impulse, 0, t, epsabs=1e-10)[0]
            rise = s.rise([t], 0.1, start=0, stop=60, order=200)[0]
            self.assertAlmostEqual(rise, target, places=6)

    def test_depth_cooling_and_discretisation(self):
        s = HeatSource(0.35, 0.6, 0.3, 0.666)
        t = np.linspace(-1.0, 4.0, 251)
        y = s.rise(t, 0.1)
        self.assertLess(abs(y.max() - s.rise(t, 0.1, order=256).max()), 0.01)
        self.assertTrue(np.all(y > s.rise(t, 0.2)))
        self.assertLess(s.rise(t, 0.1, cooling_s=1.0).max(), y.max())
        self.assertGreater(y.max(), y[0])
        self.assertGreater(y.max(), y[-1])


class RecordedComparison(unittest.TestCase):
    def test_result_set_and_reported_errors_without_a_second_inspection(self):
        import hashlib
        import json
        from drillbench.studio.contact_law import FORCE_SET

        saved = json.loads(FORCE_SET.with_name("cut-inspection.json").read_text())
        self.assertEqual(
            saved["force_set_sha256"],
            hashlib.sha256(FORCE_SET.read_bytes()).hexdigest(),
        )
        self.assertEqual(saved["observations"]["porcine_n"], 29)
        self.assertEqual(
            list(saved["retained"]), json.loads(FORCE_SET.read_text())["retained"]
        )
        for report in saved["retained"].values():
            dry = report["bovine"]
            self.assertEqual(dry["summary"]["check"]["ids"], [1, 5, 9])
            self.assertEqual(len(dry["samples"]), 9)
            check = [s for s in dry["samples"] if s["split"] == "check"]
            errors = np.abs([s["residual_n"] for s in check]).mean(0)
            np.testing.assert_allclose(
                errors, dry["summary"]["check"]["projected_ft_fn_n"]["mae"]
            )
            self.assertEqual(len(report["full_plunge_unlimited"]), 9)
            self.assertTrue(
                all(len(r["scenarios"]) == 3 for r in report["full_plunge_unlimited"])
            )
