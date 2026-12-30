"""Independent checks on the finite-volume heat step in Cartesian cells."""

from unittest import TestCase
import math
import numpy as np
from scipy.special import erfc

from drillbench.studio.thermometry import Tissue as T, PROPERTIES, kinetic, neural
from drillbench.studio.bioheat import Field, disk, surface_conductance


def build(shape, dx=1 / 3, t=37.0):
    return Field(np.full(shape, T.LIGAMENT), dx, t)


class SpatialHeat(TestCase):
    def test_circle_square_area_including_partial_rim(self):
        for radius in (1.5, 0.88):
            for n in (3, 6, 9):
                x = np.arange(-11 * n, 11 * n) / n
                a = disk(x, x, 1 / n, radius)
                self.assertTrue(np.all((a >= 0) & (a <= 1)))
                self.assertAlmostEqual(a.sum() / n**2, math.pi * radius**2, places=11)
                b = disk(x + 0.07, x - 0.04, 1 / n, radius)
                self.assertAlmostEqual(b.sum() / n**2, math.pi * radius**2, places=11)
                self.assertGreater(np.count_nonzero((b > 0) & (b < 1)), 5)

    def test_no_power_is_exactly_isothermal_and_dose_free(self):
        f = build((6, 7, 8))
        for i in range(10):
            f.advance(0.002, 0.0)
        self.assertTrue(np.all(f.temperature.numpy() == 37.0))
        self.assertEqual(f.omega.numpy().sum(), 0.0)
        self.assertEqual(f.dose.numpy().sum(), 0.0)
        self.assertEqual(f.balance().relative, 0.0)

    def test_impulse_with_threshold_cap_and_cooling_after_current_stops(self):
        f = build((1, 1, 1))
        f.source(np.ones((1, 1, 1)))
        f.advance(0.002, 10.0)
        v = PROPERTIES[T.LIGAMENT].capacity_j_mm3_k / 27
        self.assertEqual(f.temperature.numpy().item(), 100.0)
        b = f.balance()
        self.assertAlmostEqual(b.evaporative_j, 0.02 - 63 * v, places=10)
        self.assertAlmostEqual(b.stored_j, 63 * v, places=10)
        self.assertLess(b.relative, 1e-6)
        a, d = f.omega.numpy().item(), f.dose.numpy().item()
        f.advance(0.002, 0.0)
        self.assertAlmostEqual(
            (f.omega.numpy().item() - a) / (0.002 * kinetic(100.0)), 1.0, places=9
        )
        self.assertAlmostEqual(
            (f.dose.numpy().item() - d) / (0.002 * neural(100.0)), 1.0, places=9
        )
        f.boundary(np.full((1, 1, 1), 0.001))
        f.advance(0.002, 0.0, bath_c=25.0)
        self.assertLess(f.temperature.numpy().item(), 100.0)
        self.assertAlmostEqual(f.balance().boundary_j, -0.002 * 0.001 * 75.0, places=12)
        self.assertLess(f.balance().relative, 1e-6)

    def test_series_resistance_and_two_cell_conservation(self):
        f = Field(np.array([[[T.FAT, T.VESSEL]]]), 0.3, np.array([[[80.0, 25.0]]]))
        q = 0.3e-3 * (2 / (1 / 0.21 + 1 / 0.46)) * 55 * 0.01
        f.advance(0.01, 0.0)
        a, b = f.temperature.numpy().ravel()
        self.assertAlmostEqual(
            (80 - a) * PROPERTIES[T.FAT].capacity_j_mm3_k * 0.3**3, q
        )
        self.assertAlmostEqual(
            (b - 25) * PROPERTIES[T.VESSEL].capacity_j_mm3_k * 0.3**3, q
        )
        self.assertLess(abs(f.balance().stored_j), 1e-15)
        self.assertAlmostEqual(
            surface_conductance(0.47, 0.3, 500), 0.3e-3**2 / (0.15e-3 / 0.47 + 1 / 500)
        )
        self.assertAlmostEqual(
            surface_conductance(0.47, 0.3, np.inf), 2 * 0.47 * 0.3e-3
        )

    def test_surface_step_matches_half_space_at_centres(self):
        dx = 0.05
        f = build((1, 1, 180), dx)
        g = np.zeros(f.shape)
        g[0, 0, 0] = 2 * 0.47 * dx * 1e-3
        f.boundary(g)
        for i in range(1000):
            f.advance(0.001, 0.0, bath_c=77.0)
        z = (np.arange(180) + 0.5) * dx
        expected = erfc(z / (2 * math.sqrt(PROPERTIES[T.LIGAMENT].diffusivity_mm2_s)))
        actual = (f.temperature.numpy().ravel() - 37) / 40
        self.assertLess(np.max(abs(actual - expected)), 0.02)
        self.assertLess(f.balance().relative, 1e-6)

    def test_reject_invalid_grid_injection_or_explicit_step(self):
        f = build((3, 3, 3))
        for invalid in (
            np.ones((2, 1, 1)),
            np.zeros(f.shape),
            np.full(f.shape, -1.0),
            np.full(f.shape, np.nan),
        ):
            with self.assertRaises(ValueError):
                f.source(invalid)
        for dt, w in ((0.0, 0.0), (0.002, 5.0), (0.002, -1.0), (2.0, 0.0)):
            with self.assertRaises(ValueError):
                f.advance(dt, w)
        self.assertEqual(f.balance().input_j, 0.0)
        self.assertRaises(ValueError, Field, np.full((2, 2, 2), 999), 1 / 3, 37.0)
        self.assertRaises(ValueError, Field, np.ones((3, 3)), 1 / 3, 37.0)

    def test_no_tissue_dose_in_liquid_blood_or_saline(self):
        f = Field(np.array([[[T.BLOOD, T.WATER, T.VESSEL]]]), 1 / 3, 70.0)
        f.source(np.ones(f.shape))
        f.advance(0.001, 1.0)
        for metric in (f.omega, f.dose):
            np.testing.assert_array_equal(metric.numpy()[0, 0, :2], 0.0)
            self.assertGreater(metric.numpy().item(2), 0.0)
        self.assertLess(f.balance().relative, 1e-6)
