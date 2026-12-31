"""An independent laboratory frame, commanded poses and two physical faces."""

import math
import unittest

import numpy as np

from drillbench.studio.lamina import RADIUS, TOP, Experiment
from drillbench.studio.sweep import Action, Sweep
from drillbench.studio.wedge import Wedge
from scripts.research.wedge_pose import Mount, Offset, Machine, Curved


class Planes(unittest.TestCase):
    def setUp(self):
        self.w = Wedge(thickness=9, outer_x_deg=-10, inner_x_deg=-21, inner_y_deg=17)

    def test_turn_the_spindle_about_the_planned_inner_window(self):
        m = Mount(self.w, normal=True)
        x, y = np.mgrid[-1:2, -1:2]
        top, floor, ca, cb = m.profile(x, y)
        np.testing.assert_allclose(floor, -9)
        np.testing.assert_allclose(cb, 1)
        np.testing.assert_allclose(m.axes[:, 2], self.w.normals[1])
        self.assertAlmostEqual(m.axes[0, 1], 0)
        self.assertAlmostEqual(np.linalg.det(m.axes), 1)
        self.assertAlmostEqual(ca, self.w.normals[0] @ self.w.normals[1])
        np.testing.assert_allclose(m.to_bone([0, 0, -9]), [0, 0, -9], atol=1e-12)
        xyz = m.to_bone(np.stack([x, y, top], axis=-1))
        np.testing.assert_allclose(
            self.w.heights(*xyz[..., :2].transpose(2, 0, 1))[0], xyz[..., 2], atol=1e-12
        )

    def test_registration_is_hidden_from_both_planned_frames(self):
        for tilt in [False, True]:
            ok = Mount(self.w, normal=tilt)
            e = Mount(self.w, normal=tilt, error=Offset(0.5, -2))
            x, y = np.mgrid[-2:3, -2:3]
            np.testing.assert_array_equal(ok.axes, e.axes)
            np.testing.assert_array_equal(ok.start, e.start)
            for k, z in enumerate(e.profile(x, y)[:2]):
                r = e.to_bone(np.stack([x, y, z], axis=-1))
                np.testing.assert_allclose(
                    r[..., 2], self.w.heights(r[..., 0], r[..., 1])[k], atol=1e-12
                )
            # Rotating the specimen about the middle of its lower face
            # and then moving it by half a millimetre along its true normal.
            self.assertAlmostEqual(e.depth([0, 0, -9]), RADIUS + 0.5)
            self.assertAlmostEqual(ok.depth([0, 0, -9]), RADIUS)

    def test_distance_from_the_whole_ball_not_the_pole(self):
        m = Mount(self.w)
        self.assertAlmostEqual(
            m.depth([0, 0, -9 + RADIUS]), RADIUS * (1 - self.w.normals[1, 2])
        )
        n = self.w.normals[1]
        poses = (
            np.array([0, 0, -9])
            + n * np.array([RADIUS - 0.1, RADIUS - 0.6, RADIUS + 0.2])[:, None]
        )
        np.testing.assert_allclose(m.depth(poses), [0.1, 0.6, -0.2], atol=1e-12)

    def test_actual_cut_uses_surface_interpolation_and_nearest_lower_face(self):
        m = Mount(self.w)
        x, y = np.mgrid[-5:5.01:0.2, -6:6.01:0.2]
        top, base = self.w.heights(x, y)
        curve = Curved(top, base, 0.2)
        np.testing.assert_allclose(
            curve.profile(x[5:-5, 5:-5], y[5:-5, 5:-5])[1], base[5:-5, 5:-5], atol=1e-10
        )
        pose = np.array([[0, 0, -8], [0.3, 0.2, -7.8], [-0.35, -0.7, -8.5]])
        np.testing.assert_allclose(curve.depth(pose), m.depth(pose), atol=0.002)
        self.assertAlmostEqual(
            Curved(top, base + 0.3, 0.2).depth([0, 0, -8]),
            m.depth([0, 0, -8.3]),
            delta=0.002,
        )
        self.assertRaises(ValueError, Curved, top, np.full_like(base, np.nan), 0.2)

    def test_same_spindle_same_cut_in_the_zero_angle_limit(self):
        w = Wedge()
        source = Mount(w)
        a = Machine(source)
        b = Sweep(a.case, start=TOP + source.start)
        self.assertIsInstance(a.case, Experiment)
        for i in range(230):
            v = Action((0, 0, -6 if i < 175 else -1), a.case.rpm)
            tick = next(a.intervals(v))
            ref = next(b.intervals(v))
            np.testing.assert_array_equal(tick.sample.tip_mm, ref.sample.tip_mm)
            np.testing.assert_array_equal(tick.sample.force_n, ref.sample.force_n)
        self.assertGreater(a.grid.layer_mm3.sum(), 0)

    def test_actual_mujoco_spindle_tracks_rotated_command(self):
        m = Mount(self.w, normal=True)
        a = Machine(m)
        for i in range(30):
            tick = next(a.intervals(Action((0, 1, -1), a.case.rpm)))
        s = tick.sample
        lab = a.drive.robot.arm
        np.testing.assert_allclose(lab.tip, TOP + m.to_bone(s.tip_mm - TOP), atol=1e-8)
        np.testing.assert_allclose(
            lab.data.xmat[lab.tool].reshape(3, 3)[:, 2], -m.axes[:, 2], atol=1e-3
        )
        self.assertAlmostEqual(math.hypot(*a.drive.axis), 1)

    def test_initialize_at_full_tilt_on_the_steepest_development_pose(self):
        w = Wedge(
            thickness=9.481085349643292,
            outer_x_deg=-31.439880208885032,
            outer_y_deg=-24.344441347182762,
            inner_x_deg=-26.390573624999053,
            inner_y_deg=-29.550402693128085,
        )
        m = Mount(w, normal=True)
        a = Machine(m)
        np.testing.assert_allclose(
            a.drive.robot.position, TOP + m.start, rtol=0.0, atol=1e-8
        )


class AngularControl(unittest.TestCase):
    def test_transverse_and_longitudinal_heights_have_different_effects(self):
        from scripts.research.wedge_cut import Track

        r = RADIUS
        for d in [5, 10, 15, 20, 25]:
            angle = np.deg2rad(d)
            for axis in ["x", "y"]:
                w = Wedge(thickness=9.34, **{f"inner_{axis}_deg": d})
                horizontal = Track(w, "flat")
                along = Track(w, "along")
                normal = Track(w, "normal")
                m = Mount(w)
                aligned = Mount(w, normal=True)
                extent = 0 if axis == "x" else 1.5
                expected = r - (r - 0.45) * np.cos(angle) + extent * np.sin(angle)
                self.assertAlmostEqual(m.depth(horizontal.pose(1.5, -0.45)), expected)
                self.assertAlmostEqual(
                    m.depth(along.pose(1.5, -0.45)), expected if axis == "x" else 0.45
                )
                self.assertAlmostEqual(aligned.depth(normal.pose(1.5, -0.45)), 0.45)

    def test_analytic_end_vs_area_target_cannot_be_swapped(self):
        # The full centreline segment swept at a constant normal depth d
        # intersects a flat floor in a capsule of radius sqrt(2Rd-d²).
        a = (math.sqrt(36 + 32 * math.pi) - 6) / (2 * math.pi)
        depth = RADIUS - math.sqrt(RADIUS**2 - a**2)
        self.assertAlmostEqual(math.pi * a * a + 6 * a, 8.0)
        self.assertAlmostEqual(depth, 0.2701644081464296)
        self.assertGreater(0.45 - 0.125, depth)
        self.assertLess(0.45 - 0.25, depth)
        self.assertGreater(0.45 + 0.25, 0.6)
