"""Continuous collision of a blunt vertical tube with the current solid."""

import math
import unittest

import numpy as np

from drillbench.studio.applicator import meet
from drillbench.studio.current import Chamber
from drillbench.studio.wax import Film


class Applicator(unittest.TestCase):
    def setUp(self):
        # Edges of these interior voxels are on multiples of 1/6 mm.
        self.box = Chamber(1 / 6)
        self.x, self.y, self.z = self.box.xyz

    def stock(self, where):
        return np.broadcast_to(where, self.box.shape).copy()

    def check(self, stock, start, end, expect, side, point):
        center, face, p = meet(stock, self.box, start, end)
        np.testing.assert_allclose(center, expect, atol=1e-9, rtol=0)
        if side is None:
            self.assertIsNone(face)
            self.assertIsNone(p)
            return
        self.assertEqual(face.side, side)
        self.assertTrue(stock[face.cell])
        np.testing.assert_allclose(p, point, atol=1e-9, rtol=0)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(center, p)), 1)
        # A valid hit can feed the real coating state without snapping it.
        film = Film(self.box)
        film.press(stock, face, p, 0.3)
        self.assertLess(film.open_fraction(face), 1)

    def test_floor_reached_at_or_before_goal_and_held(self):
        s = self.stock(self.z < 0)
        for z in (-2, 1):
            self.check(s, (0, 0, 3), (0, 0, z), (0, 0, 1), 3, (0, 0, 0))
        self.check(s, (0, 0, 1), (0, 0, 1), (0, 0, 1), 3, (0, 0, 0))
        self.check(s, (0, 0, 1), (0, 0, -2), (0, 0, 1), 3, (0, 0, 0))
        self.check(s, (0, 0, 1), (0, 0, 3), (0, 0, 3), None, None)

    def test_equator_can_press_a_vertical_wall_but_tangent_can_lift(self):
        s = self.stock((self.x >= 1.5) & (self.z < 0))
        self.check(s, (0, 0, -2), (2, 0, -2), (0.5, 0, -2), -1, (1.5, 0, -2))
        self.check(s, (0.5, 0, -2), (0.5, 0, 3), (0.5, 0, 3), None, None)

    def test_inside_corner_chooses_a_stable_exposed_face(self):
        s = self.stock((self.x >= 2) | (self.y >= 2))
        self.check(s, (0, 0, -1), (3, 3, -1), (1, 1, -1), -1, (2, 1, -1))

    def test_rim_above_a_slot_hits_a_round_cap_not_a_flat_disk(self):
        s = self.stock((self.z < 0) & (abs(self.x) >= 0.5))
        center, face, p = meet(s, self.box, (0, 0, 2), (0, 0, -3))
        self.assertAlmostEqual(center[2], math.sqrt(0.75), places=9)
        self.assertEqual(face.side, 3)
        self.assertAlmostEqual(abs(p[0]), 0.5)
        self.assertAlmostEqual(p[2], 0)
        open_slot = self.stock((self.z < 0) & (abs(self.x) >= 1.5))
        self.check(open_slot, (0, 0, 2), (0, 0, -3), (0, 0, -3), None, None)

    def test_shaft_meets_a_constriction_without_painting_the_deeper_wall(self):
        # The cavity is wide at tip level. A lip above it blocks translation.
        s = self.stock((self.x >= 1.5) & (self.z < 0) & (self.z > -1))
        self.check(s, (0, 0, -3), (3, 0, -3), (0.5, 0, -3), None, None)

    def test_one_voxel_wall_cannot_be_crossed_between_free_endpoints(self):
        s = self.stock((0 < self.y) & (self.y < self.box.pitch) & (self.z < 1))
        self.check(s, (0, -6, -2), (0, 6, -2), (0, -1, -2), -2, (0, 0, -2))
        y = self.box.pitch
        self.check(s, (0, 6, -2), (0, -6, -2), (0, 1 + y, -2), 2, (0, y, -2))

    def test_oblique_path_and_two_grid_spacings(self):
        for h in (1 / 3, 1 / 6):
            b = Chamber(h)
            ground = np.broadcast_to(b.xyz[2] < 0, b.shape)
            center, face, point = meet(ground, b, (-2, 1, 4), (2, -1, -2))
            np.testing.assert_allclose(center, (0, 0, 1), atol=1e-9)
            self.assertEqual(face.side, 3)
            np.testing.assert_allclose(point, (0, 0, 0), atol=1e-9)

    def test_empty_stock_and_invalid_points(self):
        s = self.stock(False)
        self.check(s, (0, 0, 0), (3, 4, -1), (3, 4, -1), None, None)
        for q in ((0, math.nan, 0), (0, 0)):
            with self.assertRaises(ValueError):
                meet(s, self.box, (0, 0, 0), q)

    def test_exact_clearance_allows_a_tangential_slide_to_the_floor(self):
        # As for the suction cannula, a grazing shaft is not a transverse load.
        s = self.stock((self.z < -3) | ((self.z < 0) & (abs(self.x) >= 1)))
        self.check(s, (0, 0, 2), (0, 0, -4), (0, 0, -2), 3, (0, 0, -3))

    def test_moving_tangent_to_the_floor_cannot_coat_it_on_a_shaft_impact(self):
        s = self.stock((self.z < -4) | ((self.x >= 1.5) & (self.z < 0) & (self.z > -1)))
        self.check(s, (0, 0, -3), (3, 0, -3), (0.5, 0, -3), None, None)
