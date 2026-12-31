"""Rim restraint, contact geometry and conditional driving force checks."""

import math
import unittest
import numpy as np


class Restraint(unittest.TestCase):
    def test_only_dorsal_outer_layer_attached_after_inflation(self):
        from drillbench.studio.dura_rim import Supported, RADIUS

        a = Supported(1)
        ring = a.tube.ring
        k = set(a.solid.free)
        for i in ring[0].ravel():
            x, y, z = a.rest[i]
            if abs(y) < 8:
                self.assertEqual(3 * i in k, z <= 0 or math.hypot(x, y) < RADIUS)
        self.assertIn(3 * ring[-1, ring.shape[1] // 2, ring.shape[2] // 2], k)
        x = a.solve(0.05, a.rest)
        np.testing.assert_array_equal(x[a.attached], a.rest[a.attached])
        self.assertGreater(a.skin.contact(x, a.ball(0.05)).force_n[2], 0.0)

    def test_no_lateral_offset_is_not_a_pinch_if_the_hole_is_wide(self):
        from drillbench.studio.dura_rim import clearance, RADIUS, WALL, pinch_length

        self.assertAlmostEqual(clearance(RADIUS + 0.3, 0.0, 0.0), 0.3)
        self.assertAlmostEqual(clearance(RADIUS + 0.3, 0.2, 0.0), 0.1)
        self.assertGreater(clearance(RADIUS + 0.3, 0.2, 0.6), WALL)
        self.assertEqual(pinch_length(WALL), 0.0)
        self.assertEqual(pinch_length(0.3), 0.0)
        with self.assertRaises(ValueError):
            pinch_length(-0.1)
        for gap in (0.0, 0.05, 0.1, 0.15):
            arc = pinch_length(gap)
            reconstructed = gap + RADIUS * (1 - math.cos(arc / RADIUS))
            self.assertAlmostEqual(reconstructed, WALL)
