"""Verify sealed reference conditions without importing the optional solver."""

from unittest import TestCase

import numpy as np


class Conditions(TestCase):
    def test_training_inputs_do_not_include_unseen_probes_or_speeds(self):
        from scripts.research.patch_reference import protocols

        fit = protocols("fit")
        self.assertEqual([p.depth_mm for p in fit.values()], [0.1, 0.3, 0.5])
        self.assertEqual({p.radius_mm for p in fit.values()}, {2.0})
        self.assertEqual({p.ramp_ms for p in fit.values()}, {100.0})
        check = protocols("check")
        self.assertTrue(set(fit).isdisjoint(check))
        self.assertTrue(all(p not in fit.values() for p in check.values()))
        self.assertEqual([p.depth_mm for p in check.values()][:2], [0.2, 0.4])
        self.assertEqual({p.radius_mm for p in check.values()}, {2.0, 0.88})
        self.assertTrue({50.0, 200.0}.issubset({p.ramp_ms for p in check.values()}))
        self.assertRaises(ValueError, protocols, "extra")

    def test_late_summaries_and_unbalanced_reference(self):
        from scripts.research.patch_reference import diagnostic

        d = dict(
            mean=dict(load_n=0.002, support_n=0.00201),
            sd=dict(load_n=0.00003),
            max_geometry_gap_n=0.000001,
            unloaded_n=1e-8,
            drift_n=0.00001,
        )
        self.assertTrue(diagnostic(d)["balanced"])
        self.assertFalse(diagnostic(dict(d, drift_n=-0.0001))["balanced"])
        self.assertFalse(
            diagnostic(dict(d, mean=dict(load_n=0.0, support_n=0.005)))["balanced"]
        )
        self.assertFalse(diagnostic(dict(d, sd=dict(load_n=np.nan)))["balanced"])
