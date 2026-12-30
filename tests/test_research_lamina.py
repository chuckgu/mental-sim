"""Public layered fixture, engineering loads and measurement bounds."""

from dataclasses import replace
import math
import unittest

import numpy as np

from drillbench.studio.cut import Layer
from drillbench.studio.milling import Mill
from drillbench.studio.lamina import (
    Lamina,
    Experiment,
    specimen,
    normal_sweep,
    alarm_and_limit,
)


class Settings(unittest.TestCase):
    def test_lamina_sections_and_independent_composition(self):
        tissue = Lamina()
        self.assertAlmostEqual(tissue.thickness, 6.0)
        self.assertAlmostEqual(tissue.shell, 1.22)
        self.assertAlmostEqual(tissue.fraction, 0.24)
        for h in (1 / 3, 1 / 6):
            g = specimen(Experiment(), h=h)
            self.assertAlmostEqual(g.mill.composition.trabecular, 0.24)
            j = tuple(int(m // 2) for m in g.shape[:2])
            occupied = g.solid[j]
            layers = g.layers[j][occupied]
            self.assertAlmostEqual(float(occupied.sum()) * h, 6.0)
            np.testing.assert_array_equal(layers, layers[::-1])
            self.assertEqual(layers[0], Layer.CORTEX)
            self.assertEqual(layers[len(layers) // 2], Layer.TRABECULAR)
            self.assertTrue((layers == Layer.TRANSITION).any())
            self.assertLessEqual(abs(np.mean(layers == Layer.CORTEX) - 0.52), 0.16)
            for f in (0.13, 0.35):
                case = Experiment(lamina=replace(tissue, fraction=f))
                self.assertEqual(specimen(case, h=h).mill.composition.trabecular, f)
        for kw in [
            dict(fraction=0.12),
            dict(fraction=0.36),
            dict(thickness=0.4),
            dict(shell=0),
        ]:
            with self.assertRaises(ValueError):
                Lamina(**kw)

    def test_first_sweep_is_segment_followups_remove_a_band(self):
        from drillbench.studio.contact_law import ball_contact, reaction

        tool = Mill.for_stage("bulk")
        for d in [0.3, 0.5, 0.75, 1.0]:
            for tilt in [20.0, 90.0]:
                simple = reaction(
                    ball_contact(
                        1.65, d, 2.0, 80000, 8, tilt_deg=tilt, spin=-1, order=96
                    ),
                    tool.coefficients,
                )
                first = normal_sweep(tool, d, 2.0, tilt=tilt)
                follow = normal_sweep(tool, d, 2.0, tilt=tilt, previous=True)
                self.assertAlmostEqual(first.rate_mm3_s, simple.rate_mm3_s, places=5)
                self.assertLess(
                    abs(math.hypot(*simple.force_n) / math.hypot(*first.force_n) - 1),
                    0.01,
                )
                self.assertGreater(follow.rate_mm3_s, first.rate_mm3_s)
                self.assertLessEqual(follow.rate_mm3_s, 2.0 * 3.3 * d)
                self.assertGreater(math.hypot(*follow.force_n), 0.0)

    def test_layer_aware_guard_is_separate_from_legacy(self):
        from drillbench.studio.rig import Rig

        self.assertEqual(Rig().load_limit, 1.0)
        a, b = alarm_and_limit(0.5)
        c, d = alarm_and_limit(1.0)
        self.assertGreater(c, a)
        self.assertGreater(b, a)
        self.assertGreater(d, c)
        self.assertGreater(c, 1.6)

    def test_task_keeps_selected_burr_settings_separate(self):
        self.assertEqual(Experiment().rpm, 80000)
        diamond = Experiment(burr="diamond")
        self.assertEqual(diamond.rpm, 40000)
        self.assertEqual(diamond.mill().law, "size:bite")
        self.assertEqual(Experiment(burr="diamond", rpm=0).rpm, 0)
        for kw in [
            dict(burr="diamond", edges=8),
            dict(burr="diamond", normal_ratio=1.5),
            dict(burr="fluted", diamond_law="size:bite"),
        ]:
            with self.assertRaises(ValueError):
                Experiment(**kw)

    def test_reject_unphysical_or_unknown_task(self):
        for kw in [
            dict(feed=-1),
            dict(feed=math.nan),
            dict(increment=0.05),
            dict(increment=1.2),
            dict(rpm=82000),
            dict(burr="carbide"),
            dict(width=10.0),
            dict(power=200.0),
        ]:
            with self.assertRaises(ValueError):
                Experiment(**kw)
