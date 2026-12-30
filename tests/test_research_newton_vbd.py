"""The old simulator and its tests must stay importable without Newton."""

import sys
import unittest

import numpy as np


class Reference(unittest.TestCase):
    def test_motion_exact_and_sample_interval_independent(self):
        loaded = "newton" in sys.modules
        from scripts.research.newton_vbd import Protocol

        p = Protocol()
        self.assertEqual(len(p.path), 151)
        self.assertEqual(p.path[0], 0.0)
        self.assertEqual(p.path[25], 0.25)
        self.assertTrue((p.path[50:] == 0.5).all())
        self.assertEqual(p.first, 101)
        q = Protocol(dt_ms=1)
        self.assertTrue(np.array_equal(q.path[::2], p.path))
        self.assertEqual(q.first, 201)
        self.assertEqual(loaded, "newton" in sys.modules)
        for kw in (
            dict(dt_ms=3.0),
            dict(hold_ms=80),
            dict(radius_mm=0),
            dict(stiffness_n_m=-1),
            dict(iterations=0),
            dict(depth_mm=float("nan")),
        ):
            with self.assertRaises(ValueError):
                Protocol(**kw)

    def test_determinism_excludes_time_and_checks_the_trajectory(self):
        from scripts.research.newton_vbd import compare

        a = {"digest": "a", "wall_s": 1.0, "x": 0.25}
        self.assertTrue(compare(a, dict(a, wall_s=2.0)))
        self.assertFalse(compare(a, dict(a, digest="b")))
        self.assertFalse(compare(a, dict(a, x=0.4)))

    def test_experiment_requires_independent_repeats_and_a_fixed_protocol(self):
        from scripts.research.elastic_study import conditions, assess
        from dataclasses import asdict

        p, options = conditions()["standard"]
        self.assertEqual(p.dt_ms, 2)
        self.assertEqual(conditions()["half_dt"][0].dt_ms, 1)
        self.assertEqual(options["pitch_mm"], 0.5)
        data = dict(
            protocol=asdict(p),
            **options,
            mean=dict(load_n=0.08, support_n=0.079),
            sd=dict(load_n=0.004),
            bonded_n=0.1,
            drift_n=0.0002,
            min_j_at_endpoints=0.5,
            max_geometry_gap_n=0.0001,
            unloaded_n=0.0,
        )
        metrics = assess("standard", data)
        self.assertAlmostEqual(metrics["difference_pct"], -20.0)
        self.assertTrue(metrics["balanced"])
        self.assertFalse(assess("standard", dict(data, drift_n=0.012))["balanced"])
        self.assertFalse(
            assess("standard", dict(data, mean=dict(load_n=0.08, support_n=0.064)))[
                "balanced"
            ]
        )
        self.assertRaises(ValueError, assess, "half_dt", data)
