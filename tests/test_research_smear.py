"""Burr transfer follows geometric contact over the exposed staircase."""

import math
import unittest

import numpy as np

from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.wax import Face, Film, Wax
from drillbench.studio.wax_flow import WaxFlow, WaxWound
from drillbench.studio.wound import Lesion

CENTER = (0.0, 0.0, -19 / 6)
R = 1.65


def groove(n):
    """Sweep a ball along (1,2,0) and down to the same physical centre."""
    box = Chamber(1 / n)
    x, y, z = box.xyz
    block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
    radius2 = (2 * x - y) ** 2 / 5 + np.maximum(CENTER[2] - z, 0) ** 2
    return box, block, block & (radius2 >= R**2)


def plane():
    b = Chamber()
    z = b.xyz[2]
    s = np.broadcast_to((z < 0) & (z > -b.pitch), b.shape).copy()
    return b, s


class Smear(unittest.TestCase):
    def test_one_placement_closes_oblique_burr_groove_on_both_grids(self):
        areas = []
        for n in (3, 6):
            b, block, s = groove(n)
            water = WaxFlow(b, device="cpu")
            z = b.xyz[2]
            w = WaxWound(
                water,
                block,
                block & (z < -1.8) & (z > -4.2),
                Lesion(49.1),
                wax=Wax(hold_mmhg=60),
            )
            water.geometry(s, Boundary(tip=(0.0, 0.0, 13.0), irrigation=0), sources=w)
            self.assertAlmostEqual(w.lumen_mm2, 1 / 9)
            self.assertEqual(w.model.vein_conductance, 0.1)
            w.film.smear(s, CENTER, R, 0.3)
            w.film.lift()
            self.assertEqual(w.model.vein_conductance, 0)
            self.assertGreater(w.model.wall_conductance, 0)
            self.assertTrue({1, -1, 2, -2, 3} <= set(q.side for q in w.film.faces))
            area = sum(1 - w.film.open_fraction(q) for q in w.film.faces) * b.pitch**2
            self.assertAlmostEqual(w.film.volume_mm3, area * w.film.wax.max_mm)
            areas.append(area)
        self.assertLess(abs(areas[0] - areas[1]) / areas[1], 0.15)

    def test_normal_and_gap_on_both_sides_of_one_cell(self):
        b, s = plane()
        p = (0, 0, R)
        film = Film(b)
        film.smear(s, p, R, 0.3)
        self.assertEqual({q.side for q in film.faces}, {3})
        expected = math.pi * ((R + film.wax.max_mm) ** 2 - R**2)
        self.assertAlmostEqual(film.volume_mm3 / 0.2, expected, delta=0.01)
        q = Face((b.shape[0] // 2, b.shape[1] // 2, b.shape[2] // 2 - 1), -3)
        self.assertEqual(film.open_fraction(q), 1)
        below = Film(b)
        below.smear(s, (0.0, 0.0, -b.pitch - R), R, 0.3)
        self.assertEqual({q.side for q in below.faces}, {-3})
        gap = Film(b)
        gap.smear(s, (0.0, 0.0, R + film.wax.max_mm + 1e-5), R, 0.3)
        self.assertEqual(gap.volume_mm3, 0)

    def test_open_floor_does_not_receive_wax_at_a_distance(self):
        b, s = plane()
        x, y, z = b.xyz
        s &= x * x + y * y > 1.5**2
        s |= np.broadcast_to((z < -1) & (z > -2), s.shape)
        film = Film(b)
        film.smear(s, (0, 0, R), R, 0.3)
        self.assertEqual(film.faces, ())

    def test_contact_clock_and_thickness_are_invariant_to_subdivision(self):
        b, _, s = groove(3)
        one = Film(b)
        ten = Film(b)
        one.smear(s, CENTER, R, 0.1)
        for _ in range(10):
            ten.smear(s, CENTER, R, 0.01, faces=one.faces)
        self.assertEqual(set(one.faces), set(ten.faces))
        self.assertGreater(one.volume_mm3, 0)
        for q in one.faces:
            np.testing.assert_array_equal(one.thickness_mm(q), ten.thickness_mm(q))
            np.testing.assert_array_equal(one.contact_s(q), ten.contact_s(q))
        self.assertEqual(one.load(49.1), 0)
        one.lift()
        self.assertGreater(one.load(49.1), 0)
        self.assertFalse(one.faces)

    def test_motion_stops_old_contact_clocks_and_recut_forgets_removed_stock(self):
        b, s = plane()
        film = Film(b)
        q = Face((b.shape[0] // 2, b.shape[1] // 2, b.shape[2] // 2 - 1), 3)
        film.smear(s, (0, 0, R), R, 0.01)
        film.smear(s, (0.8, 0, R), R, 0.01)
        a = film.thickness_mm(q)
        self.assertAlmostEqual(a.min(), 0.2 / 30)
        self.assertAlmostEqual(a.max(), 0.4 / 30)
        self.assertEqual(film.contact_s(q).min(), 0)
        self.assertEqual(film.contact_s(q).max(), 0.02)
        cached = film.faces
        s[q.cell] = False
        film.smear(s, (0, 0, R), R, 0.01, faces=cached)
        self.assertNotIn(q, film.faces)

    def test_rejects_non_geometry_and_invalid_times(self):
        b, s = plane()
        f = Film(b)
        for p, r, t in ((CENTER, 0, 0.1), (CENTER, R, 0), ((math.inf, 0, 0), R, 0.01)):
            with self.assertRaises(ValueError):
                f.smear(s, p, r, t)
        with self.assertRaises((ValueError, TypeError)):
            f.smear(s, CENTER, R, 0.1, faces=[6])

    def test_sweep_across_new_faces_keeps_dwell_local_after_lift_and_break(self):
        b, s = plane()
        f = Film(b)
        central = Face((b.shape[0] // 2, b.shape[1] // 2, b.shape[2] // 2 - 1), 3)
        # The growing touched region forces the packed work space to move.
        for dx in (0.0, 0.5, 2.0, 3.0, -3.0):
            f.smear(s, (dx, 0, R), R, 0.01)
        np.testing.assert_allclose(f.thickness_mm(central), 0.2 * 2 / 30)
        np.testing.assert_array_equal(f.contact_s(central), 0)
        snap = f.copy()
        f.lift()
        self.assertGreater(f.load(2.0), 0)
        self.assertGreater(snap.volume_mm3, f.volume_mm3)
        f.smear(s, (0.0, 0.0, R), R, 0.01)
        np.testing.assert_allclose(f.thickness_mm(central), 0.2 * 3 / 30)
        np.testing.assert_allclose(f.contact_s(central), 0.01)
        np.testing.assert_allclose(snap.thickness_mm(central), 0.2 * 2 / 30)
        f.lift()
        f.load(49.1)
        self.assertFalse(f.faces)
        f.smear(s, (0.0, 0.0, R), R, 0.01)
        np.testing.assert_allclose(f.thickness_mm(central), 0.2 / 30)
