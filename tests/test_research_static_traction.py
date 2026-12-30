"""Finite difference audit for the independent static force balance in mm, N."""

from unittest import TestCase

import numpy as np


class Static(TestCase):
    @staticmethod
    def one():
        from scripts.research.indentation import Fixture, Elastic
        from scripts.research.static_traction import Solid

        mesh = Fixture(
            np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
            ),
            np.array([[0, 1, 2, 3]]),
            np.array([True, True, True, False]),
        )
        return Solid(mesh, Elastic())

    def test_virtual_work_and_all_tangent_columns_on_a_sheared_tetrahedron(self):
        s = self.one()
        x = s.points + np.array(
            [
                [0.02, 0.01, 0.0],
                [0.04, -0.02, 0.04],
                [0.05, 0.0, 0.02],
                [0.15, 0.11, 0.08],
            ]
        )
        e, f, j = s.energy(x)
        self.assertGreater(e, 0.0)
        self.assertGreater(j, 0.0)
        k = s.tangent(x).toarray()
        np.testing.assert_allclose(k, k.T, atol=1e-13)
        np.testing.assert_allclose(f.sum(axis=0), 0.0, atol=1e-13)
        for n in range(x.size):
            d = np.zeros_like(x)
            d.flat[n] = 1.0e-6
            up, fu, _ = s.energy(x + d)
            lo, fl, _ = s.energy(x - d)
            self.assertAlmostEqual((up - lo) / 2.0e-6, f.flat[n], delta=1.0e-9)
            np.testing.assert_allclose((fu - fl).ravel() / 2.0e-6, k[:, n], atol=1.0e-9)

    def test_one_cell_exact_solution_support_and_volume_limit(self):
        from scripts.research.indentation import Elastic

        s = self.one()
        mu, lam = Elastic().lame_pa
        pressure = 0.1 * (lam + 2 * mu) * 1e-6
        force = np.zeros_like(s.points)
        force[3, 2] = pressure / 3.0
        x, stats = s.balance(force)
        self.assertAlmostEqual(x[3, 2], 3.3, places=11)
        self.assertAlmostEqual(stats["min_j"], 1.1)
        self.assertAlmostEqual(stats["support_mn"], -pressure * 1000 / 3.0)
        self.assertLess(stats["residual_n"], 1.0e-10)
        x[3, 2] = -3.0
        self.assertRaises(ValueError, s.energy, x)
        force[2, 1] = 0.1
        self.assertRaises(ValueError, s.balance, force)
