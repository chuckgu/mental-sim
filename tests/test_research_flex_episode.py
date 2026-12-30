"""Predeclared controls of the coupled window diagnostic."""

from unittest import TestCase

import numpy as np


class WindowProtocol(TestCase):
    def test_same_intact_approach_then_load_and_lift(self):
        from scripts.research.flex_episode import course
        from drillbench.studio.lamina import RADIUS

        a, b = [list(course(n)) for n in ("burr-dura", "burr-ligament")]
        self.assertEqual(a[:61], b[:61])
        self.assertEqual(a[60].note, "widen")
        self.assertAlmostEqual(RADIUS - a[61].arm.target_mm[2], 6.90)
        self.assertAlmostEqual(RADIUS - b[61].arm.target_mm[2], 7.90)
        self.assertEqual(len(a), 83)
        self.assertEqual(len(b), 87)
        for sequence in (a, b):
            self.assertTrue(all(c.arm.rpm == 80000.0 for c in sequence))
            self.assertGreater(sequence[-1].arm.target_mm[2], RADIUS + 1.0)
            self.assertTrue(all(not c.water.valve for c in sequence))

    def test_extra_flow_cells_must_be_open_and_wet(self):
        from scripts.research.flex_episode import opened
        from drillbench.studio.current import FREE, STOCK, BURR, TUBE, WALL, POCKET

        old = np.array([True] * 7 + [False])
        what = np.array([FREE, STOCK, BURR, TUBE, WALL, POCKET, FREE, FREE])
        velocity = np.arange(24.0).reshape(8, 3)
        n, u = opened(old, what, velocity)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(u, np.linalg.norm(velocity[6]))
        self.assertEqual(opened(~old, np.full(len(old), STOCK), velocity), (0, 0.0))

    def test_never_pass_an_unreached_waypoint_or_park_a_turning_mill_in_bone(self):
        from scripts.research.flex_episode import next_tube, PARK, ABOVE, DOWN
        from drillbench.studio.cannula import PORTAL

        stay = next_tube(0, (0.0, 0.0, 1.0), PORTAL)
        self.assertEqual(stay, 0)
        self.assertEqual(next_tube(0, PARK, PORTAL), 1)
        self.assertEqual(next_tube(1, PARK, (1.0, 0.0, 3.4)), 1)
        self.assertEqual(next_tube(1, PARK, ABOVE), 2)
        self.assertEqual(next_tube(2, PARK, (0.0, 0.0, -5.0)), 2)
        self.assertEqual(next_tube(2, PARK, DOWN), 3)
        self.assertEqual(next_tube(3, PARK, DOWN), 4)
        self.assertEqual(next_tube(4, PARK, DOWN), 4)
        self.assertEqual(next_tube(4, PARK, ABOVE), 5)
        self.assertEqual(next_tube(5, PARK, PORTAL), 6)
