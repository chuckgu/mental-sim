"""Measurement checks for two faces of a posterior arch. No CT or GPU needed."""

import unittest

import numpy as np

from drillbench.studio.laminar_window import (
    Envelope,
    RangeError,
    TOOL_RADIUS,
    disk,
    metrics,
    uncertainty,
    axial_section,
    axis_frame,
)


class LocalThickness(unittest.TestCase):
    def setUp(self):
        self.u, self.v = np.mgrid[-95:96, -120:121:1] * 0.05
        self.zone = disk(self.u, self.v)
        self.sheet = Envelope(
            self.u * 0.2 + 7 - 0.1 * self.v, 0.2 * self.u + 0.15 * self.v, 0.05
        )

    def test_footprint_and_angular_conventions(self):
        self.assertAlmostEqual(
            self.zone.sum() * 0.05**2,
            np.pi * TOOL_RADIUS**2 + 6 * TOOL_RADIUS,
            delta=0.16,
        )
        self.assertAlmostEqual(np.ptp(self.v[self.zone]), 6.3)
        self.assertAlmostEqual(np.ptp(self.u[self.zone]), 3.3)
        m = metrics(self.sheet)
        self.assertAlmostEqual(m["range_mm"], 6.3 * 0.25)
        self.assertAlmostEqual(m["center_mm"], 7)
        self.assertAlmostEqual(
            m["outer_deg"], np.degrees(np.arctan(np.hypot(0.2, 0.1)))
        )
        t = np.array([-0.2, 0.1, 1])
        b = np.array([-0.2, -0.15, 1])
        self.assertAlmostEqual(
            m["between_deg"],
            np.degrees(np.arccos(t @ b / np.linalg.norm(t) / np.linalg.norm(b))),
        )

    def test_invalid_ray_is_not_an_opening(self):
        self.sheet.inner[95, 121] = np.nan
        with self.assertRaises(RangeError):
            metrics(self.sheet)
        self.sheet.inner[95, 121] = 8
        with self.assertRaises(RangeError):
            metrics(self.sheet)

    def test_corner_in_box_is_outside_the_path_of_the_ball(self):
        # Same 6.3 by 3.3 bounding dimensions, a different support.
        wedge = Envelope(7 + 0.5 * self.u + 0.5 * self.v, self.v * 0.0, 0.05)
        self.assertAlmostEqual(metrics(wedge, rectangle=True)["range_mm"], 4.8)
        self.assertLess(metrics(wedge)["range_mm"], 4)
        check = uncertainty(wedge, np.eye(3), rectangle=True)
        self.assertAlmostEqual(
            check["min_range_mm"], 4.8 - 1 - np.sqrt(1.5), delta=0.006
        )

    def test_missing_corner_cannot_be_filled_for_the_rectangle(self):
        self.sheet.outer[(self.u > 1.5) & (self.v > 3)] = np.nan
        self.assertAlmostEqual(metrics(self.sheet)["range_mm"], 6.3 * 0.25)
        with self.assertRaisesRegex(RangeError, "missing_chord"):
            metrics(self.sheet, rectangle=True)

    def test_one_native_voxel_of_total_dilation(self):
        mat = np.diag([1.0, 1.0, 2.0])
        flat = Envelope(np.full_like(self.u, 6), np.zeros_like(self.v), 0.05)
        result = uncertainty(flat, mat)
        self.assertAlmostEqual(result["outward"]["center_mm"], 8)
        self.assertAlmostEqual(result["inward"]["center_mm"], 4)
        self.assertEqual(result["min_range_mm"], 0)
        self.assertAlmostEqual(result["max_range_mm"], 4)
        self.assertAlmostEqual(result["bias_range_mm"], 0)

    def test_oblique_half_voxel_uses_the_native_metric(self):
        # Use the support of an ellipsoid as an independent planar solution.
        for side in (-1, 1):
            mat = axis_frame(side).T @ np.diag([2.0, 1.0, 1.0])
            n = np.array([-0.2, 0.1, 1])
            m = np.array([-0.2, -0.15, 1])
            delta = 0.5 * (np.linalg.norm(n @ mat) + np.linalg.norm(m @ mat))
            result = uncertainty(self.sheet, mat)
            for key, sgn in (("inward", -1), ("outward", 1)):
                self.assertAlmostEqual(
                    result[key]["center_mm"], 7 + sgn * delta, delta=0.006
                )
                self.assertAlmostEqual(
                    result[key]["range_mm"], 6.3 * 0.25, delta=1.0e-8
                )
                self.assertAlmostEqual(
                    result[key]["between_deg"],
                    metrics(self.sheet)["between_deg"],
                    delta=1.0e-8,
                )

    def test_erosion_and_coherent_offsets_do_not_force_same_conclusion(self):
        m = uncertainty(self.sheet, np.eye(3))
        self.assertLess(m["bias_range_mm"], 1.0e-6)
        self.assertGreater(m["max_range_mm"], 3.5)
        self.assertEqual(m["min_range_mm"], 0)
        slant = Envelope(7 + self.v, self.u * 0.0, 0.05)
        m = uncertainty(slant, np.eye(3))
        # At the steepest and shallowest positions local errors may have opposite signs.
        self.assertAlmostEqual(m["min_range_mm"], 6.3 - (1 + np.sqrt(2)), delta=0.007)

    def test_constant_thickness_can_have_a_resolvably_sloped_canal_floor(self):
        tilted = Envelope(7 + self.v * 0.5, self.v * 0.5, 0.05)
        m = uncertainty(tilted, np.eye(3))
        self.assertAlmostEqual(metrics(tilted)["range_mm"], 0)
        self.assertAlmostEqual(
            m["min_inner_span_mm"], 3.15 - np.hypot(1, 0.5), delta=0.006
        )
        self.assertAlmostEqual(
            m["max_inner_span_mm"], 3.15 + np.hypot(1, 0.5), delta=0.006
        )
        self.assertAlmostEqual(m["bias_inner_span_mm"], 0)

    def test_outer_wedge_cannot_establish_canal_slope(self):
        tilted = Envelope(7 + self.v, self.u * 0.0, 0.05)
        m = uncertainty(tilted, np.eye(3))
        self.assertGreater(m["min_range_mm"], 3.8)
        self.assertEqual(m["min_inner_span_mm"], 0.0)
        self.assertEqual(m["max_inner_span_mm"], 1.0)

    def test_loss_of_one_edge_after_erosion_is_reported(self):
        patch = Envelope(np.full_like(self.u, 7), self.u * 0, 0.05)
        patch.outer[self.v > 3.5] = np.nan
        m = uncertainty(patch, np.eye(3))
        self.assertIsNone(m["inward"])
        self.assertIsNone(m["min_range_mm"])
        self.assertIsNone(m["min_inner_span_mm"])

    def test_local_frame_is_orthonormal_and_mirrors_the_two_sides(self):
        left, right = axis_frame(-1), axis_frame(1)
        for f in (left, right):
            np.testing.assert_allclose(f.T @ f, np.eye(3), atol=1.0e-12)
            self.assertAlmostEqual(np.linalg.det(f), 1.0)
            self.assertGreater(f[1, 1], 0)
            self.assertGreater(f[2, 2], 0)
        np.testing.assert_allclose(left[:, 2] * [-1, 1, 1], right[:, 2])


class Projection(unittest.TestCase):
    def test_subvoxel_intercepts_and_deep_gap(self):
        z = np.arange(-12, 35, 0.25)
        signal = np.clip(0.5 + np.minimum(z - 1.16, 6.83 - z), 0.0, 1.0)
        signal[z < -6] = 1.0
        upper, lower, gap = axial_section(signal[None, None, :], z)
        self.assertAlmostEqual(upper.item(), 6.83)
        self.assertAlmostEqual(lower.item(), 1.16)
        self.assertAlmostEqual(gap.item(), 1.16 + 6.125)

    def test_no_bone_or_truncated_chord(self):
        z = np.arange(-10, 20, 0.2)
        for x in (np.zeros_like(z), np.ones_like(z), z > 3, z < -6):
            upper, lower, gap = axial_section(x[None, None, :], z)
            self.assertFalse(np.isfinite(upper.item()) or np.isfinite(lower.item()))


class PosteriorSite(unittest.TestCase):
    @staticmethod
    def ideal():
        # An anterior body, an empty canal and a finite caudal arch with a dorsal crest.
        r, s, p = np.mgrid[-34:35, -35:36, -40:61].astype(float)
        body = (abs(r) < 22) & (abs(s) < 14) & (p < -3) & (p >= -33)
        plate = (abs(r) < 16) & (s >= -18) & (s < 10) & (p >= 12) & (p <= 20)
        ridge = (abs(r) < 4) & (s >= -18) & (s < 10) & (p > 20) & (p <= 40)
        return (body | ridge | plate).astype("u1") * 23

    def test_symmetric_windows_are_in_the_inferior_half_outside_the_ridge(self):
        from drillbench.studio.laminar_window import local_frame, landmark, posterior

        a = self.ideal()
        frame = local_frame(a, 23, np.eye(3))
        np.testing.assert_allclose(frame.axes, np.eye(3), atol=0.02)
        roof = posterior(a, 23, frame)
        for side in (-1, 1):
            site = landmark(roof, side)
            x, y, z = site.origin
            self.assertAlmostEqual(x * side, 6.25, delta=0.7)
            self.assertLess(y, (site.low + site.high) * 0.5)
            self.assertGreater(y - 3.15, site.low)
            self.assertAlmostEqual(z + frame.center[2] - 40, 16.0, delta=0.3)
            self.assertGreater(side * x - site.edge, TOOL_RADIUS)

    def test_without_the_arch_the_body_cannot_substitute_for_it(self):
        from drillbench.studio.laminar_window import local_frame, landmark, posterior

        a = self.ideal()
        a[:, :, 40:] = 0
        with self.assertRaises(RangeError):
            f = local_frame(a, 23, np.eye(3))
            landmark(posterior(a, 23, f), 1)

    def test_missing_level_and_missing_spinous_landmark_are_distinct(self):
        from drillbench.studio.laminar_window import local_frame, landmark, posterior

        a = self.ideal()
        with self.assertRaisesRegex(RangeError, "absent"):
            local_frame(a, 22, np.eye(3))
        a[:, :, 61:] = 0
        f = local_frame(a, 23, np.eye(3))
        with self.assertRaisesRegex(RangeError, "ridge"):
            landmark(posterior(a, 23, f), -1)

    def test_physical_frame_retains_pose_if_storage_axes_change(self):
        from drillbench.studio.laminar_window import local_frame

        a = self.ideal()
        x = local_frame(a, 23, np.eye(3))
        y = local_frame(np.transpose(a, (1, 0, 2)), 23, np.eye(3)[:, [1, 0, 2]])
        np.testing.assert_allclose(x.axes, y.axes, atol=0.005)
        np.testing.assert_allclose(x.center, y.center[[1, 0, 2]], atol=0.05)

    def test_sharp_tilted_approach_crosses_the_actual_sheet(self):
        from drillbench.studio.laminar_window import extract, Frame, Site

        x, y, z = np.mgrid[-30:31, -26:27, -30:31:1]
        # z=+/-3.5 boundaries, fixed known end points, even under oblique approach.
        a = ((abs(z) <= 3) & (abs(x) <= 25)).astype("u1") * 23
        f = Frame(np.array([30.0, 26.0, 30.0]), np.eye(3), np.eye(3), 0.0)
        for side in (-1, 1):
            site = Site(side, np.array([0.0, 0.0, 0.0]), -10, 10, 4.0)
            data = extract(a, 23, f, site)
            g = metrics(data.sheet)
            w = axis_frame(side)[:, 2]
            self.assertAlmostEqual(g["center_mm"], 7 / w[2], delta=0.05)
            self.assertAlmostEqual(g["between_deg"], 0, delta=0.4)
            self.assertAlmostEqual(
                g["outer_deg"], np.rad2deg(np.arccos(w[2])), delta=0.35
            )
            self.assertAlmostEqual(g["range_mm"], 0.0, delta=0.08)
            self.assertEqual(data.obstructed_fraction, 0.0)

    def test_different_dorsal_label_is_reported_but_not_added_to_thickness(self):
        from drillbench.studio.laminar_window import extract, Frame, Site

        a = np.zeros((63, 63, 81), dtype="u1")
        a[:, :, 27:34] = 23
        a[:, :, 47:52] = 22
        f = Frame(np.array([31.0, 31.0, 30.0]), np.eye(3), np.eye(3), 0.0)
        site = Site(1, np.zeros(3), -10, 10, 4.0)
        d = extract(a, 23, f, site)
        self.assertAlmostEqual(d.obstructed_fraction, 1.0)
        self.assertAlmostEqual(
            metrics(d.sheet)["center_mm"], 7 / axis_frame(1)[2, 2], delta=0.05
        )


class PairedSurface(unittest.TestCase):
    def test_public_height_fields_keep_coordinates_and_the_two_faces(self):
        import json

        u, v = np.mgrid[-100:101, -130:131] * 0.05
        sheet = Envelope(
            4.5 + 0.23 * u - 0.27 * v + 0.0004, -4.0 + 0.33 * v + 0.003 * u, 0.05
        )
        packed = sheet.pack()
        # No native volume, affine, or scan position is required to read it.
        self.assertEqual(set(packed), {"outer_um", "inner_um", "pitch_mm"})
        decoded = Envelope.unpack(json.loads(json.dumps(packed, allow_nan=False)))
        self.assertEqual(decoded.outer.shape, (51, 65))
        np.testing.assert_allclose(decoded.coordinates()[1][0, [0, -1]], [-6.4, 6.4])
        for a, b in zip(
            decoded.at(u[sheet.window()], v[sheet.window()]),
            (sheet.outer, sheet.inner),
            strict=True,
        ):
            np.testing.assert_allclose(a, b[sheet.window()], atol=0.000501)
        x, y = decoded.at(8.0, 0.0)
        self.assertFalse(np.isfinite(x) or np.isfinite(y))

    def test_missing_margin_is_null_and_cannot_extend_bone(self):
        import json

        u, v = np.mgrid[-100:101, -130:131] * 0.05
        sheet = Envelope(
            np.where(u > 4, np.nan, 2.0), np.where(u > 4, np.nan, -2.0), 0.05
        )
        pub = sheet.pack()
        self.assertIn("null", json.dumps(pub, allow_nan=False))
        got = Envelope.unpack(pub)
        self.assertTrue(np.isnan(got.at(4.4, 0.0)[1]))
        with self.assertRaises(ValueError):
            Envelope.unpack(dict(pub, pitch_mm=2.0))
        with self.assertRaises(ValueError):
            Envelope.unpack(dict(pub, inner_um=pub["outer_um"]))
