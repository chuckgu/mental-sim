"""Only the mineral part of a bulk cut becomes solid grains."""

from dataclasses import replace
import unittest

import numpy as np
from drillbench.studio.cut import Layer, PARCEL, MARROW, PhaseStep, kinetic_j
from drillbench.studio.fragments import FragmentLaw
from drillbench.studio.material import Composition


class CompositionTest(unittest.TestCase):
    def test_one_cubic_mm_and_specific_work_scale(self):
        c = Composition()
        self.assertAlmostEqual(c.mineral[Layer.TRABECULAR], 0.133)
        self.assertAlmostEqual(c.mineral[Layer.CORTEX], 0.95)
        self.assertAlmostEqual(c.mineral[Layer.TRANSITION], (0.133 + 0.95) / 2)
        layers = np.arange(3).repeat(4)
        fractions = c.mineral[layers]
        solid, marrow = c.separate(layers, np.ones(len(layers)))
        np.testing.assert_array_equal(solid, fractions)
        np.testing.assert_array_equal(solid + marrow, np.ones(len(layers)))
        np.testing.assert_allclose(c.work_scale[layers] * 0.95, fractions)
        for kw in (
            dict(trabecular=-1),
            dict(cortex=1.1),
            dict(trabecular=0.95, cortex=0.9),
            dict(transition_mix=float("nan")),
        ):
            with self.assertRaises(ValueError):
                Composition(**kw)

    def test_marrow_is_transmitted_but_not_given_mineral_density(self):
        p = np.zeros(1, dtype=PARCEL)
        p["volume_mm3"] = 0.133
        p["diameter_mm"] = 0.1
        p["velocity_mm_s"] = 0.0, 0.0, 1000.0
        m = np.zeros(1, dtype=MARROW)
        m["volume_mm3"] = 0.867
        power = kinetic_j(p)
        step = PhaseStep(
            0.002,
            0.002,
            p,
            rpm=60000,
            removed_mm3=1,
            marrow=m,
            velocity_mm_s=(0.0, 0.0, -1.0),
            force_n=(0.0, 0.0, power * 5e5),
        )
        step.validate()
        self.assertAlmostEqual(step.mineral_mm3, 0.133)
        self.assertAlmostEqual(step.marrow_mm3, 0.867)
        self.assertAlmostEqual(step.kinetic_j, 0.5 * 0.133e-9 * 2000.0)
        self.assertFalse(step.marrow.flags.writeable)
        m["volume_mm3"] = 0.9
        self.assertAlmostEqual(step.marrow_mm3, 0.867)
        with self.assertRaises(ValueError):
            replace(step, marrow=m).validate()
        for field, value in (
            ("position_mm", np.nan),
            ("volume_mm3", -1),
            ("layer", 255),
        ):
            a = step.marrow.copy()
            a[field] = value
            with self.assertRaises(ValueError):
                replace(step, marrow=a).validate()

    def test_geometry_sensitivity_crosses_the_reporting_threshold(self):
        law = FragmentLaw()
        low = replace(law, thickness_mm=0.2193, spacing_mm=0.7745)
        self.assertLess(low.strut_mm, law.strut_mm)
        self.assertLess(
            low.spectrum(Layer.TRABECULAR, 1.5).coarse,
            law.spectrum(Layer.TRABECULAR, 1.5).coarse,
        )

    def test_layer_order_and_geometry_in_a_ct_slab(self):
        from drillbench.studio.material import material_map

        class Slab:
            labels = np.zeros((9, 9, 9), np.uint8)
            labels[1:8, 1:8, 1:8] = 23
            center = np.zeros(3)
            xyz = np.moveaxis(np.indices(labels.shape), 0, -1)
            hu = np.zeros_like(labels, dtype=np.int16)
            hu[1] = 800
            intensity = hu

        layers, depth = material_map(Slab())
        self.assertEqual(layers[1, 4, 4], Layer.CORTEX)
        self.assertEqual(layers[4, 4, 4], Layer.TRABECULAR)
        self.assertLess(depth[1, 4, 4], depth[4, 4, 4])
        self.assertFalse(layers.flags.writeable)
