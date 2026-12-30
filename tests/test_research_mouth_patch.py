"""Mouth, projection and rim kinematics in mm."""

from unittest import TestCase
import numpy as np


class Lip(TestCase):
    def test_annulus_and_disk_on_a_flat_moving_surface(self):
        from drillbench.studio.mouth_patch import Aperture

        p = np.array(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]
        )
        m = Aperture(p, [[0, 1, 2], [0, 2, 3]], 0.7, 0.9)
        self.assertAlmostEqual(m.area_mm2, np.pi * 0.7**2)
        np.testing.assert_allclose(m.weights.sum(axis=1), 1.0)
        np.testing.assert_allclose(m.weights.mean(axis=0) @ p, 0.0, atol=1.0e-13)
        rise = np.array([1.0, 1.0, 1.0, 1.0])
        patch = m.follow(rise)
        self.assertEqual(patch.limit(0.25), (-0.25, 1.0))
        for g, s in ((0.0, 0.0), (0.175, 0.5), (0.35, 1.0), (0.40, 1.0)):
            opening, projection = patch.state(g, 0.0)
            self.assertAlmostEqual(opening, s)
            self.assertAlmostEqual(projection, 1.0 if s < 1.0 else 0.0)
        self.assertAlmostEqual(patch.state(0.25, -0.075)[0], 0.5)

    def test_tilted_plane_first_contact_and_uncovered_area(self):
        from drillbench.studio.mouth_patch import Aperture

        p = np.array(
            [[-1.0, -1.0, -0.1], [1.0, -1.0, 0.1], [1.0, 1.0, 0.1], [-1.0, 1.0, -0.1]]
        )
        mesh = Aperture(p, [[0, 1, 2], [0, 2, 3]], 0.7, 0.9)
        k = mesh.follow(np.ones(4))
        self.assertAlmostEqual(k.zero, 0.09)
        self.assertAlmostEqual(k.limit(0.2)[0], -0.2)
        self.assertTrue(0.0 < k.state(0.0, 0.0)[0] < 1.0)
        x = mesh.weights.mean(axis=0)
        # Half of a symmetric disk is unobstructed.
        p[[0, 3], 0] = 0.0
        half = Aperture(p, [[0, 1, 2], [0, 2, 3]], 0.7, 0.9)
        self.assertAlmostEqual(half.weights.mean(axis=0).sum(), 0.5, delta=0.01)
        self.assertAlmostEqual(x.sum(), 1.0)
        self.assertRaises(ValueError, Aperture, p, [[0, 1, 2]], 0.7, 0.5)

    def test_legacy_upper_faces_and_pressure_virtual_work(self):
        from drillbench.studio.mouth_patch import above
        from drillbench.studio.spring_mode import calibrated

        for name in ("nerve", "dura", "ligament", "muscle"):
            mode = calibrated(name).mode
            m = above(mode.tissue)
            self.assertGreater(m.weights.mean(axis=0).sum(), 0.8)
            b = -mode.phi[:, 2]
            patch = m.follow(b)
            # Positive x displaces the centre away from the cannula.
            s, leverage = patch.state(0.1, 0.0)
            self.assertTrue(0 < s < 1)
            self.assertGreater(leverage, 0.1)
            x, arm = patch.limit(0.1)
            self.assertLess(x, 0.0)
            self.assertGreater(arm, 0.0)
            self.assertAlmostEqual(patch.gap(0.1, x), 0.0, delta=1e-12)
            self.assertGreater(patch.gap(0.1, x + 0.0001), 0.0)
            self.assertLess(patch.gap(0.1, x - 0.0001), 0.0)
            np.testing.assert_allclose(
                m.weights @ b, patch.load_shape, rtol=1.0e-12, atol=1.0e-12
            )
