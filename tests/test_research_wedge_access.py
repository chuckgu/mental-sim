"""Collision screening in the CT frame. No masks, cuts or GPU required."""

import unittest
import numpy as np

from drillbench.studio.wedge import Wedge
from drillbench.studio.lamina import RADIUS
from scripts.research.wedge_pose import Mount, Offset
from scripts.research.wedge_access import screen, RIDGE, UPPER, ridge, LIMIT, SHAFT


class Access(unittest.TestCase):
    def setUp(self):
        self.m = Mount(Wedge(thickness=9))
        self.path = np.array([[0, -1.5, 2], [0, 1.5, -6], [0, 0, 1.0]])

    def test_before_the_arm_starts_the_ball_must_already_have_passed(self):
        cloud = np.array([[1.6, -1.5, 25.0]])
        self.assertAlmostEqual(screen(cloud, self.path, self.m), 1.6 - RADIUS)

    def test_stem_reaches_a_vertebra_never_touched_by_the_head(self):
        cloud = np.array([[1.0, 1.5, 28.0]])
        self.assertAlmostEqual(screen(cloud, self.path, self.m), 1.0 - SHAFT)
        self.assertEqual(screen(cloud + 10, self.path, self.m), LIMIT)

    def test_stem_does_not_extend_below_the_actual_head(self):
        self.assertEqual(screen(np.array([[0, 0, -12]]), self.path, self.m), LIMIT)
        cloud = np.array([[0.4, 0, -5.0]])
        # closest XY sample is too high. Another sample that actually reaches
        # z=-6 has a head 1 mm below this point and 1.5 mm to its side.
        d = min(np.sqrt(0.4**2 + 1.5**2) - SHAFT, np.sqrt(0.4**2 + 1.5**2 + 1) - RADIUS)
        self.assertAlmostEqual(screen(cloud, self.path, self.m), d)

    def test_frame_and_hidden_offset_move_together(self):
        m = Mount(
            Wedge(thickness=9, inner_x_deg=18, inner_y_deg=14),
            normal=True,
            error=Offset(0.5, -2),
        )
        pt = np.array([[0.05, 1.5, -6]])
        self.assertAlmostEqual(screen(m.to_bone(pt), self.path, m), 0.05 - RADIUS)

    def test_spinous_proxy_uses_side_independent_medial_mask_and_only_posterior(self):
        q = np.array([[0, 0, -0.1], [0, 2, 0.2], [-4, 0, 5], [4, 0, 5], [4.01, 1, 6]])
        np.testing.assert_array_equal(
            ridge(q, 4.0, 0.0), [False, True, True, True, False]
        )
        self.assertNotEqual(RIDGE, UPPER)


class TwoChords(unittest.TestCase):
    def test_only_the_chord_at_the_aim_is_stock_the_other_is_an_obstacle(self):
        from scripts.research.wedge_access import chord

        z = np.arange(-12.0, 20.01, 0.2)
        v = (((z > -9.31) & (z < -1.31)) | ((z > 13.51) & (z < 14.31))).astype(float)
        hi, lo, over = chord(v[None, None, :], z, np.array([[-5.0]]))
        self.assertAlmostEqual(float(hi[0, 0]), -1.3)
        self.assertAlmostEqual(float(lo[0, 0]), -9.3)
        np.testing.assert_array_equal(over[0, 0], (z > 13.51) & (z < 14.31))
        for mid in [4.0, -11.0, 30.0]:
            hi, lo, over = chord(v[None, None, :], z, np.array([[mid]]))
            self.assertTrue(np.isnan(lo).all() and np.isnan(hi).all())

    def test_one_chord_agrees_with_the_unrotated_extractor(self):
        from scripts.research.wedge_access import chord
        from drillbench.studio.laminar_window import axial_section

        z = np.linspace(-6, 6, 61)
        v = np.where(abs(z) < 3.0, 1.0, 0.0)[None, None, :].repeat(2, axis=1)
        v[0, 0, 15] = 0.3
        v[0, 1, 45] = 0.75
        hi, lo, over = chord(v, z, np.zeros((1, 2)))
        a, b, _ = axial_section(v, z)
        np.testing.assert_allclose(hi, a)
        np.testing.assert_allclose(lo, b)
        self.assertFalse(over.any())


class PathAudit(unittest.TestCase):
    def test_fast_path_agrees_with_exhaustive_moving_balls_and_vertical_stems(self):
        rng = np.random.default_rng(7)
        m = Mount(
            Wedge(thickness=8, inner_x_deg=20, inner_y_deg=-12),
            normal=True,
            error=Offset(-0.5, -2),
        )
        for _ in range(25):
            points = rng.uniform([-5, -6, -15], [5, 6, 34], (24, 3))
            samples = rng.uniform([-0.1, -1.6, -6], [0.1, 1.6, 3], (62, 3))
            delta = points[:, None, :] - samples
            ball = np.min(np.linalg.norm(delta, axis=2)) - RADIUS
            stem = (
                np.min(
                    np.where(
                        delta[:, :, 2] >= 0,
                        np.linalg.norm(delta[:, :, :2], axis=2),
                        np.inf,
                    )
                )
                - SHAFT
            )
            approach = points - m.start
            approach[:, 2] = np.minimum(approach[:, 2], 0)
            nose = np.min(np.linalg.norm(approach, axis=1)) - RADIUS
            self.assertAlmostEqual(
                screen(m.to_bone(points), samples, m), min(ball, stem, nose, LIMIT)
            )

    def test_unresolved_gaps_include_exactly_the_declared_band(self):
        from scripts.research.wedge_report import uncertainty

        self.assertTrue(uncertainty(dict(upper=0.115, medial=1.7), 1.0))
        self.assertFalse(uncertainty(dict(upper=1.1, medial=1.7), 1.0))
        self.assertTrue(uncertainty(dict(upper=-0.2, medial=1.7), 1.0))
        self.assertFalse(uncertainty(dict(upper=-1.1, medial=1.7), 1.0))
