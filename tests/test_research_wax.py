"""Geometric and load tests. No fluid step or emitter label is needed."""

import math
import unittest

import numpy as np

from drillbench.studio.current import Chamber
from drillbench.studio.wax import Face, Film, Wax


def plate(n=3):
    b = Chamber(1 / n)
    s = np.zeros(b.shape, bool)
    k = b.shape[2] // 2
    s[2:-2, 2:-2, k] = True
    face = Face((b.shape[0] // 2, b.shape[1] // 2, k), 3)
    return b, s, face


class Coating(unittest.TestCase):
    def test_continuous_contact_accumulates_to_the_cap_then_lift_resets_the_clock(self):
        b, s, face = plate()
        layer = Film(b, Wax(max_mm=0.2, dwell_s=0.3, hold_mmhg=40))
        pt = face.center(b)
        self.assertEqual(layer.open_fraction(face), 1)
        layer.press(s, face, pt, 0.1)
        layer.press(s, face, pt, 0.05)
        self.assertEqual(layer.open_fraction(face), 0)
        np.testing.assert_allclose(layer.thickness_mm(face), 0.1)
        np.testing.assert_allclose(layer.contact_s(face), 0.15)
        # The tool supports the patch while it is held.
        self.assertEqual(layer.load(49.1), 0)
        layer.lift()
        np.testing.assert_array_equal(layer.contact_s(face), 0)
        layer.load(18)
        np.testing.assert_allclose(layer.thickness_mm(face), 0.1)
        layer.press(s, face, pt, 0.2)
        np.testing.assert_allclose(layer.thickness_mm(face), 0.2)
        np.testing.assert_allclose(layer.contact_s(face), 0.2)
        layer.press(s, face, pt, 0.6)
        np.testing.assert_allclose(layer.thickness_mm(face), 0.2)

    def test_overload_opens_permanently_and_a_probe_copy_does_not(self):
        b, s, face = plate()
        layer = Film(b)
        layer.press(s, face, face.center(b), 0.15)
        probe = layer.copy()
        probe.lift()
        self.assertEqual(probe.load(20), 0)
        self.assertGreater(probe.load(20.001), 0)
        self.assertEqual(probe.open_fraction(face), 1)
        probe.load(0)
        self.assertEqual(probe.open_fraction(face), 1)
        self.assertEqual(layer.open_fraction(face), 0)
        np.testing.assert_allclose(layer.contact_s(face), 0.15)
        probe.press(s, face, face.center(b), 0.3)
        probe.lift()
        self.assertEqual(probe.load(40), 0)
        self.assertGreater(probe.load(40.001), 0)

    def test_plane_direction_and_recut(self):
        b, s, face = plate()
        other = Face(face.cell, -3)
        layer = Film(b)
        layer.press(s, face, face.center(b), 0.3)
        layer.lift()
        self.assertEqual(layer.open_fraction(other), 1)
        # A channel moved by a new cut does not inherit the old coating.
        s[face.cell] = False
        layer.recut(s)
        self.assertEqual(layer.open_fraction(face), 1)
        self.assertNotIn(face, layer.faces)
        self.assertGreater(layer.volume_mm3, 0)
        s[face.cell] = True
        self.assertEqual(layer.open_fraction(face), 1)
        layer.press(s, other, other.center(b), 0.15)
        self.assertEqual(layer.open_fraction(other), 0)
        self.assertEqual(layer.open_fraction(face), 1)
        s[:] = False
        layer.recut(s)
        self.assertEqual(layer.volume_mm3, 0)

    def test_disk_area_and_volume_in_mm_on_two_grids(self):
        for n in (3, 6):
            b, s, face = plate(n)
            wax = Wax(radius_mm=0.75)
            layer = Film(b, wax)
            layer.press(s, face, face.center(b), 0.3)
            area = math.pi * 0.75**2
            self.assertAlmostEqual(layer.volume_mm3, area * 0.2, delta=0.002)
            self.assertTrue(any(0 < layer.open_fraction(f) < 1 for f in layer.faces))
            # Moving across the surface resets only contacts which were lost.
            far = Face((face.cell[0] + n, *face.cell[1:]), 3)
            layer.press(s, far, far.center(b), 0.02)
            np.testing.assert_array_equal(layer.contact_s(face), 0)
            np.testing.assert_allclose(layer.contact_s(far), 0.02)

    def test_disk_does_not_bridge_a_slot_or_coat_a_buried_face(self):
        b, s, face = plate()
        x, y, z = face.cell
        s[x + 1, :, :] = False
        layer = Film(b, Wax(radius_mm=1.0))
        layer.press(s, face, face.center(b), 0.1)
        self.assertEqual(layer.open_fraction(Face((x + 2, y, z), 3)), 1)
        with self.assertRaises(ValueError):
            layer.press(s, face, face.center(b) + [0, 0, 0.1], 0.3)
        with self.assertRaises(ValueError):
            layer.press(s, face, face.center(b) + [0.5, 0, 0], 0.3)
        s[x, y, z + 1] = True
        with self.assertRaises(ValueError):
            layer.press(s, face, face.center(b), 0.3)

    def test_two_thicknesses_on_a_face_break_independently(self):
        b, s, face = plate()
        layer = Film(b, Wax(radius_mm=2 / 3))
        layer.press(s, face, face.center(b), 0.15)
        x, y, z = face.cell
        near = Face((x + 2, y, z), 3)
        part = layer.open_fraction(near)
        self.assertTrue(0 < part < 1)
        layer.press(s, near, near.center(b), 0.15)
        layer.lift()
        self.assertEqual(layer.open_fraction(near), 0)
        layer.load(25, exposed=[near])
        self.assertEqual(layer.open_fraction(near), part)
        # No load across the shielded part of the wall.
        self.assertEqual(layer.open_fraction(face), 0)

    def test_invalid_parameters_and_contact_do_not_add_material(self):
        for kw in (
            dict(radius_mm=0),
            dict(max_mm=math.inf),
            dict(dwell_s=-1),
            dict(hold_mmhg=math.nan),
        ):
            with self.assertRaises(ValueError):
                Wax(**kw)
        b, s, face = plate()
        layer = Film(b)
        for duration in (-0.1, 0, math.nan):
            with self.assertRaises(ValueError):
                layer.press(s, face, face.center(b), duration)
        with self.assertRaises(ValueError):
            Face(face.cell, 0)
        with self.assertRaises(ValueError):
            layer.load(math.nan)
        self.assertEqual(layer.volume_mm3, 0)

    def test_equal_pressure_is_invariant_to_contact_time_step(self):
        b, s, face = plate()
        for count in (1, 150, 300):
            layer = Film(b)
            for _ in range(count):
                layer.press(s, face, face.center(b), 0.15 / count)
            layer.lift()
            self.assertEqual(layer.load(20), 0)
            self.assertGreater(layer.load(math.nextafter(20, 21)), 0)


class RenderThickness(unittest.TestCase):
    def test_a_thin_wall_hides_the_film_on_its_other_side(self):
        b, s, face = plate()
        layer = Film(b)
        p = face.center(b)
        layer.press(s, face, p, 0.15)
        layer.lift()
        z = np.array([0.0, 0.0, 1.0])
        mid = p - z * b.pitch * 0.5
        points = np.array(
            [
                p + z * b.pitch * 0.5,
                mid,
                mid,
                p - z * b.pitch,
                p + z * (b.pitch + 0.001),
            ]
        )
        normals = [z, z, -z, -z, z]
        self.assertTrue(np.allclose(layer.cover(points, normals), [0.1, 0.1, 0, 0, 0]))
        back = Face(face.cell, -3)
        layer.press(s, back, back.center(b), 0.3)
        np.testing.assert_allclose(
            layer.cover(points, normals), [0.1, 0.1, 0.2, 0.2, 0]
        )
        np.testing.assert_allclose(layer.cover([mid, mid], [[1, 0, 0], [0, 0, 0]]), 0)

    def test_nearest_face_and_local_patch_follow_the_cut(self):
        b, s, face = plate()
        layer = Film(b, Wax(radius_mm=2 / 3))
        p = face.center(b)
        points = np.array([p, p + [0.6, 0, 0], p + [0.72, 0, 0]])
        normals = [0.02, 0.1, 1]
        np.testing.assert_array_equal(layer.cover(points, normals), 0)
        layer.press(s, face, p, 0.15)
        layer.lift()
        np.testing.assert_allclose(layer.cover(points, normals), [0.1, 0.1, 0])
        # Queries have no effect on mechanics.
        volume = layer.volume_mm3
        before = layer.version
        self.assertTrue(
            np.allclose(layer.cover(points.reshape(1, 3, 3), normals), [[0.1, 0.1, 0]])
        )
        self.assertEqual(layer.version, before)
        self.assertEqual(layer.volume_mm3, volume)
        layer.load(25)
        np.testing.assert_array_equal(layer.cover(points, normals), 0)

    def test_select_nearer_sheet_and_correct_axis(self):
        b, s, face = plate()
        x, y, z = face.cell
        # Stand two plates facing -x with a one-cell slot.
        s.fill(False)
        s[x, :, :] = s[x + 2, :, :] = True
        left = Face((x, y, z), -1)
        right = Face((x + 2, y, z), -1)
        layer = Film(b)
        layer.press(s, left, left.center(b), 0.1)
        layer.press(s, right, right.center(b), 0.3)
        p = left.center(b)
        q = right.center(b)
        norm = (-1.0, 0.1, 0.1)
        np.testing.assert_allclose(
            layer.cover([p + [b.pitch * 0.9, 0, 0], q - [b.pitch * 0.9, 0, 0]], norm),
            [0.2 / 3, 0.2],
        )
        self.assertAlmostEqual(float(layer.cover(p, norm)), 0.2 / 3)
        s[x, :, :] = False
        layer.recut(s)
        self.assertEqual(float(layer.cover(p, norm)), 0.0)
        with self.assertRaises(ValueError):
            layer.cover([[1, 2]], norm)

    def test_normal_direction_and_pitch_cutoff(self):
        b, s, face = plate(6)
        layer = Film(b)
        p = face.center(b)
        layer.press(s, face, p, 0.3)
        z = np.array([0.0, 0.0, 1.0])
        points = np.stack([p + b.pitch * z, p + (b.pitch + 1.0e-5) * z])
        np.testing.assert_allclose(layer.cover(points, z), [0.2, 0])
        with self.assertRaises(ValueError):
            layer.cover(p, 1.0)
        self.assertEqual(layer.cover(np.zeros((0, 3)), z).shape, (0,))
