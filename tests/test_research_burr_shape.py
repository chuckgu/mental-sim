import math
import unittest

import numpy as np

from drillbench.studio.burr import DEPTH, FLUTED, LAND, RAKE, fluted, relief

R, NECK, EDGES = 1.65, 1.08, 8


class FlutedShape(unittest.TestCase):
    def setUp(self):
        self.v, self.f, self.n, self.tags = fluted(R, EDGES, NECK)
        a, b, c = (self.v[self.f[:, i]] for i in range(3))
        self.mid = (a + b + c) / 3
        self.face = np.cross(b - a, c - a)

    def test_edges_touch_the_swept_sphere_and_nothing_leaves_it(self):
        r = np.linalg.norm(self.v, axis=1)
        self.assertAlmostEqual(r.max(), R, places=12)
        self.assertAlmostEqual(r.min(), R * (1 - DEPTH), places=9)
        self.assertTrue(np.all(np.einsum("ij,ij->i", self.mid, self.face) > 0))
        self.assertTrue(np.all(self.tags == FLUTED))
        self.assertTrue(np.isfinite(self.n).all())

    def test_one_edge_per_pitch(self):
        belt = np.abs(self.v[:, 2]) < 0.02 * R
        edge = self.v[belt & (np.linalg.norm(self.v, axis=1) > R - 1e-9)]
        turn = np.arctan2(edge[:, 1], edge[:, 0]) % math.tau
        # Adjacent teeth repeat an edge point, so count separate angles.
        turn = np.unique(turn.round(6))
        self.assertEqual(len(turn), EDGES)
        np.testing.assert_allclose(np.diff(turn), math.tau / EDGES, atol=2e-6)

    def test_rake_faces_lead_the_motion(self):
        # As in milling, the tangential motion is axis x offset, and the axis
        # points from the shank to the tip.
        push = np.cross([0.0, 0.0, 1.0], self.mid)
        side = np.einsum("ij,ij->i", self.face, push)
        side /= np.linalg.norm(self.face, axis=1) * np.linalg.norm(push, axis=1)
        middle = np.abs(self.mid[:, 2]) < 0.5 * R
        # Only the steep faces are close to radial, and the helix turns them
        # by 46 degrees from the motion. All must face forward.
        steep = middle & (np.abs(side) > 0.5)
        self.assertGreater(steep.sum(), 8 * EDGES)
        self.assertTrue(np.all(side[steep] > 0))

    def test_turning_flutes_carry_chips_towards_the_shank(self):
        # Hold a point beside the tool and let it turn from +x to +y. The edge
        # that passes there must move from the tip (+z) to the shank (-z).
        edge = self.v[np.linalg.norm(self.v, axis=1) > R - 1e-9]
        turn = np.arctan2(edge[:, 1], edge[:, 0])
        near = (np.abs(turn) < 0.3) & (np.abs(edge[:, 2]) < 0.35 * R)
        z = edge[near, 2]
        self.assertGreater(near.sum(), 6)
        # One edge crosses this window. Its angle grows towards the tip.
        slope = np.polyfit(z, turn[near], 1)[0]
        self.assertGreater(slope * R, 0.8)

    def test_shank_joins_a_round_neck(self):
        ring = np.hypot(self.v[:, 0], self.v[:, 1])
        inside = (self.v[:, 2] < 0) & (ring < NECK)
        self.assertTrue(inside.any())
        np.testing.assert_allclose(
            np.linalg.norm(self.v[inside], axis=1), R, atol=1e-12
        )

    def test_profile_is_continuous(self):
        s = np.array([0, LAND, LAND + 1e-9, RAKE, RAKE + 1e-9, 1])
        np.testing.assert_allclose(relief(s), [0, 0.1, 0.1, 1, 1, 0], atol=1e-6)

    def test_bad_shape(self):
        for bad in ((0, 8, 0.5), (1.65, 1, 1.0), (1.0, 8, 1.2), (math.nan, 8, 1)):
            with self.assertRaises(ValueError):
                fluted(*bad)


if __name__ == "__main__":
    unittest.main()
