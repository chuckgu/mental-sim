"""Independent time and speed integrations of the same dilute drag law."""

from unittest import TestCase
import numpy as np
from scipy.integrate import quad
from drillbench.studio.release_drag import AIR, SALINE, travel, horizontal
from scripts.research.release_drag import distribution


class DragScale(TestCase):
    def test_speed_quadrature_crosses_the_piecewise_switch(self):
        for medium in AIR, SALINE:
            for d in (0.015, 0.125, 0.42):
                factor = d * 1e-3 * medium.rho / medium.mu
                switch = 1000.0 / factor
                for speed in (1e-5, 0.28, 11.0, switch * 0.999, switch, switch * 1.5):
                    # SI acceleration of a sphere from dynamic pressure.
                    def ds(v):
                        r = factor * v
                        cd = 24.0 * (1.0 + 0.15 * r**0.687) / r if r < 1000 else 0.44
                        return v / (0.75 * medium.rho * cd * v * v / (2000 * d * 1e-3))

                    truth = quad(ds, 0, speed, points=[switch], epsabs=1e-14)[0] * 1000
                    self.assertAlmostEqual(
                        travel(1000 * speed, d, medium) / truth, 1.0, places=8
                    )

    def test_zero_speed_stokes_and_shapes(self):
        v = np.array([0, 1.0e-6, 2.0e-6])
        d = np.array([[0.01], [0.015]])
        out = travel(v, d, SALINE)
        self.assertEqual(out.shape, (2, 3))
        np.testing.assert_array_equal(out[:, 0], 0.0)
        np.testing.assert_allclose(
            out, v * 2000 * d**2 / (18.0e6 * SALINE.mu), rtol=1.0e-5
        )
        for speed, m in [(-1, 0.01), (np.nan, 0.015), (4, 0), (1, np.inf)]:
            with self.assertRaises(ValueError):
                travel(speed, m, AIR)

    def test_gravity_cannot_increase_horizontal_distance(self):
        for medium in AIR, SALINE:
            for d, v in [(0.035, 280.0), (0.125, 11000.0), (0.42, 11000.0)]:
                analytic = travel(v, d, medium)
                self.assertAlmostEqual(
                    horizontal(v, d, medium, gravity=0.0) / analytic, 1.0, places=6
                )
                ratio = horizontal(v, d, medium) / analytic
                self.assertTrue(0.0 < ratio <= 1.0 + 1.0e-6, ratio)
        self.assertLess(horizontal(280.0, 0.42, AIR), 0.90 * travel(280.0, 0.42, AIR))

    def test_statistics_weight_by_volume_and_only_count_once(self):
        v = np.array([0.01, 1.0, 0.1, 0.5])
        w = np.array([28.0, 1.0, 5.0, 8.0])
        row = distribution(v, w)
        self.assertEqual(row["median_mm"], 0.01)
        self.assertEqual(row["p95_mm"], 0.5)
        self.assertAlmostEqual(row["above_one_cell"], 9.0 / 42)
        self.assertEqual(row["above_one_head"], 0.0)
        for bad in [w * -1.0, np.zeros(4), np.array([1.0])]:
            with self.assertRaises(ValueError):
                distribution(v, bad)
