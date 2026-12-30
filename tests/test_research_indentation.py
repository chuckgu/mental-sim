"""Reference force and mechanical equilibrium, independent of optional Newton."""

from unittest import TestCase
import math

import numpy as np
from scripts.research.indentation import Elastic, Support, hertz_n, bonded_n, reaction


class Load(TestCase):
    def test_hertz_in_millimetres_and_bonded_layer(self):
        m = Elastic()
        self.assertAlmostEqual(hertz_n(m, 2.0, 0.5), 0.08359456635318707, places=14)
        self.assertAlmostEqual(
            bonded_n(m, 2.0, 0.5, 10.0), 0.09324438454660931, places=14
        )
        self.assertAlmostEqual(
            bonded_n(m, 2.0, 0.5, 1e12), hertz_n(m, 2.0, 0.5), places=12
        )
        self.assertEqual(bonded_n(m, 2.0, 0.0, 10.0), 0.0)
        self.assertAlmostEqual(
            bonded_n(Elastic(kpa=200.0), 2.0, 0.5, 10.0),
            2 * bonded_n(m, 2.0, 0.5, 10.0),
        )
        self.assertAlmostEqual(
            bonded_n(m, 6.0, 1.5, 30.0), 9 * bonded_n(m, 2.0, 0.5, 10.0)
        )
        for datum in (0.0, -10.0, math.nan):
            self.assertRaises(ValueError, bonded_n, m, 2.0, 0.5, datum)
        self.assertRaises(ValueError, Elastic, nu=0.5)

    def test_flat_contact_and_mirror_pairs(self):
        points = np.array(
            [[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.6, 0.0, 0.0], [3.0, 0.0, 0.0]]
        )
        # Positions in metres, contact stiffness in N/m. Only the centre node touches.
        np.testing.assert_allclose(
            reaction(points * 0.001, [0.0, 0.0, 0.0008], 0.001, 1000.0),
            [0.0, 0.0, 0.2],
            atol=1e-13,
        )
        x = reaction(points * 0.001, [0.0, 0.0, 0.0007], 0.001, 1000.0)
        self.assertAlmostEqual(x[0], 0.0)
        self.assertGreater(x[2], 0.3)
        self.assertRaises(ValueError, reaction, points, [0.0, 0.0, 0.0], 0.1, 1.0)

    def test_affine_uniaxial_compression_and_units(self):
        x = (
            np.array(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]]
            )
            * 0.001
        )
        fixed = np.array([1, 1, 1, 0], bool)
        m = Elastic()
        s = Support(x, [[0, 1, 2, 3]], fixed, m)
        np.testing.assert_allclose(s.force(x), 0.0, atol=1e-14)
        z = x.copy()
        z[3, 2] *= 0.9
        mu, lam = m.lame_pa
        f = 0.1 * (2 * mu + lam) * 3e-6 / 3
        np.testing.assert_allclose(s.force(z), [0.0, 0.0, f], atol=1.0e-14)
        self.assertAlmostEqual(s.min_j(z), 0.9, places=12)
        z[3, 2] *= -1
        self.assertLess(s.min_j(z), 0)
        self.assertRaises(ValueError, s.force, z)
        self.assertRaises(ValueError, Support, x, [[1, 0, 2, 3]], fixed, m)

    def test_reaction_equals_virtual_work_on_the_support(self):
        x = (
            np.array([[0, 0, 0], [1, 0, 0], [0.1, 1, 0], [0.5, 0.2, 1.0]], float)
            * 0.001
        )
        fixed = np.array([1, 1, 1, 0], bool)
        m = Elastic()
        s = Support(x, [[0, 1, 2, 3]], fixed, m)
        z = x.copy()
        z[3] += [0.0001, -0.0002, -0.0002]
        mu, lam = m.lame_pa
        A = (x[1:] - x[0]).T

        def energy(y):
            F = (y[1:] - y[0]).T @ np.linalg.inv(A)
            J = np.linalg.det(F)
            return (
                np.linalg.det(A)
                / 6
                * (
                    mu / 2 * ((F**2).sum() - 3.0)
                    - mu * (J - 1.0)
                    + 0.5 * (lam + mu) * (J - 1.0) ** 2
                )
            )

        for axis in range(3):
            d = np.zeros_like(z)
            d[fixed, axis] = 1.0e-9
            grad = (energy(z + d) - energy(z - d)) / (2.0e-9)
            self.assertAlmostEqual(s.force(z)[axis], grad, delta=1e-9)

    def test_bonded_block_geometry_and_contact_origin(self):
        from scripts.research.indentation import block, Support

        for pitch in (1.0, 0.5, 1.0 / 3):
            f = block(pitch)
            s = Support(f.points_mm * 1e-3, f.cells, f.fixed, Elastic())
            n = round(10.0 / pitch)
            self.assertEqual(len(f.cells), 5 * n**3)
            self.assertEqual(f.fixed.sum(), (n + 1) ** 2)
            self.assertAlmostEqual(s.det.sum() / 6, 1e-6, places=15)
            self.assertAlmostEqual(f.touch_z(2.0), 2.0, places=13)
            self.assertTrue(np.all(f.points_mm[f.fixed, 2] == -10.0))
            # Closed volume, no hanging internal faces.
            e = f.cells
            faces = np.concatenate([np.delete(e, i, axis=1) for i in range(4)])
            _, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
            self.assertEqual((count == 1).sum(), 12 * n**2)
            self.assertEqual(count.max(), 2)
        self.assertRaises(ValueError, block, 0.71)
        self.assertRaises(ValueError, block, 0.5, width_mm=10.3)
