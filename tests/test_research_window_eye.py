"""The compliant fixture extends above and below the original water box."""

import unittest
import numpy as np

from drillbench.scope.optics import CAM, SIZE
from drillbench.studio.cloud import SUSPENDED
from drillbench.studio.current import Boundary, Fluid
from drillbench.studio.flex_window import Deep
from drillbench.studio.lamina import TOP
from drillbench.studio.particles import Particles
from drillbench.studio.turbidity import clarity
from drillbench.studio.visibility import Aperture
from tests.test_research_veil import CENTRE, X, cloud, frame, rays
from drillbench.studio.window_eye import look, wet


class DeepOpticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fluid = f = Fluid(Deep())
        f.update(None, Boundary(tip=(0.0, 0.0, 40.0), mouth=None, irrigation=0.0))
        cls.depth = np.zeros((SIZE, SIZE), np.float32)

    def test_integrates_every_axis_to_its_own_wall_or_first_pixel_surface(self):
        f = self.fluid
        s = cloud(0)
        z = np.where(X < -100, 5.0, np.where(X < 0, 19.0, 0.0))
        a = self.fluid.box
        blood = np.zeros(a.shape, np.float32)
        blood[1:-1, 1:-1, 1:-1] = 0.01
        _, column, _ = look(s, frame(s), z, f, blood)
        d = rays()
        o = CAM.origin - TOP
        low = (a.lower - o) / d
        high = (-a.lower - o) / d
        start = np.maximum(0.0, np.minimum(low, high).max(axis=2))
        stop = np.maximum(low, high).min(axis=2)
        stop = np.where(z > 0, np.minimum(stop, z / (d @ CAM.axes[2])), stop)
        true = np.maximum(stop - start, 0.0)
        np.testing.assert_allclose(
            column[CENTRE], 0.01 * true[CENTRE], atol=1.0e-5, rtol=0.001
        )
        self.assertGreater(np.max(true[CENTRE]), 18.0)
        self.assertTrue((true[CENTRE] == 0).any())

    def test_sees_blood_only_in_the_extension_on_either_side(self):
        f = self.fluid
        s = cloud(0)
        at = f.box.xyz[2]
        # Centred rays cross both strata. A nearby opaque object cuts off the lower one.
        for sign in (1, -1):
            p = (
                np.broadcast_to(
                    (sign * at > 8.25) & (sign * at < 9.25), f.box.shape
                ).astype("f")
                * 0.05
            )
            _, column, _ = look(s, frame(s), np.where(X < 0, 19.0, 0.0), f, p)
            mid = SIZE // 2
            self.assertGreater(column[mid, mid], 0.035)
            if sign == 1:
                self.assertGreater(column[mid, mid - 1], 0.035)
            else:
                self.assertEqual(column[mid, mid - 1], 0.0)

    def test_fines_at_8_7_mm_match_the_meter_and_only_the_new_lid_excludes_them(self):
        f = self.fluid
        s = cloud(26000)
        s.position_mm[:, 2] = 8.7
        p = Particles(f, s)
        p.end = len(s.time_s)
        p.status.assign(np.full(p.end, SUSPENDED, np.int32))
        goal = clarity(Aperture(p).observe())
        shot = frame(s)
        self.assertTrue(wet(shot, f.box).all())
        path, _, _ = look(s, shot, self.depth, f, None)
        self.assertTrue(0.1 < goal < 0.93, goal)
        self.assertLess(abs(np.exp(-path[CENTRE]).mean() - goal), 0.02)
        shot.xyz[:, 2] = 9.30
        self.assertFalse(wet(shot, f.box).any())
        path, _, _ = look(s, shot, self.depth, f, None)
        self.assertFalse(np.any(path))

    def test_rejects_old_blood_shape(self):
        s = cloud(0)
        with self.assertRaisesRegex(ValueError, "blood"):
            look(s, frame(s), self.depth, self.fluid, np.zeros((51, 51, 50)))
