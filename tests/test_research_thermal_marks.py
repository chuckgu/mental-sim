"""Independent spatial checks for the post-incision end points."""

import numpy as np
from unittest import TestCase

from drillbench.studio.thermal_marks import RimGauge, contact_areas
from drillbench.studio.thermal_fixture import Fixture
from drillbench.studio.thermometry import Tissue
from drillbench.studio.hemostasis import Vessels, Setting
from drillbench.studio.window import outline, tool_mask, Chamber
from drillbench.studio.probe_path import programme, TARGETS


def site(n):
    b = Chamber(1 / n)
    v = Vessels()
    dt = 0.003 / n
    for label, tip, last in programme(True, dt):
        v.step(tip, dt)
        if label == "lower" and last:
            break
    return Fixture.make(b, np.zeros(b.shape, bool), outline(b, v), v.sites, 4 / 3)


class Marks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [site(n) for n in (3, 6)]

    def test_depth_must_be_contiguous_from_the_surface(self):
        for g in self.models:
            m = RimGauge(g)
            u = np.zeros(g.labels.shape)
            i, j, k = m.voxels[0].T
            w = m.weights[0]
            # An isolated deeper hot band cannot move the connected front.
            u[i, j, k - 2] = 3.0
            cols = m.front(u)
            self.assertEqual(cols, (0.0, 0.0))
            u[i, j, k] = 1.0
            self.assertAlmostEqual(m.front(u)[0], g.box.pitch)
            self.assertEqual(m.front(u)[1], 0.0)
            self.assertGreater(np.count_nonzero(w), 1)
            u[i[0], j[0], k[0]] = 0.0
            self.assertAlmostEqual(m.front(u)[0], g.box.pitch * (1 - w[0]))
            u[i, j, k - 1] = 3.0
            self.assertGreater(m.front(u)[0], g.box.pitch * (1 - w[0]))
            u.fill(np.nan)
            self.assertRaises(FloatingPointError, m.front, u)

    def test_temperature_comparison_samples_fat_touching_the_nerve(self):
        for g in self.models:
            p = RimGauge(g)
            i, j, k = p.sensor
            self.assertEqual(g.labels[i, j, k], Tissue.FAT)
            self.assertEqual(g.labels[i, j, k - 1], Tissue.NERVE)
            x = np.full(g.labels.shape, 37.0)
            x[i, j, k] = 38.25
            self.assertEqual(p.rise(x), 1.25)
            self.assertAlmostEqual(p.position_mm[2], g.z[k])
            self.assertEqual(len(p.position_mm), 3)
            self.assertTrue(p.position_mm[1] < 0)

    def test_exposed_area_uses_only_eligible_wet_faces(self):
        for g in self.models:
            for tip in TARGETS.values():
                free = (g.labels[:, :, g.pad :] == 0) & ~tool_mask(g.box, tip)
                r = contact_areas(g, tip, Setting().tip, free)
                self.assertGreater(r["disc_mm2"], r["wet_mm2"])
                self.assertGreater(r["wet_mm2"], 0.0)
                self.assertLessEqual(r["disc_mm2"], np.pi * tip.radius_mm**2)
                self.assertAlmostEqual(r["tissue_fraction"], 1.0)
