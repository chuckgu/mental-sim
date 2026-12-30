"""No tuning on held-out runs. Compute errors against the same vertices and clock."""

import unittest
from types import SimpleNamespace
import numpy as np


class Comparison(unittest.TestCase):
    def test_exact_perturbations_of_force_motion_and_field(self):
        from scripts.research.spring_checks import errors
        from scripts.research.newton_vbd import Protocol

        p = Protocol()
        q = np.zeros((3, 3))
        trace = np.zeros((len(p.path), 8))
        trace[:, 2] = 0.04
        trace[:, 5] = 0.1
        ref = SimpleNamespace(
            protocol=p,
            final_mm=np.array([[0.0, 0.0, -0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            history=trace,
            force_n=0.04,
        )
        actual = np.zeros((len(p.path), 2))
        actual[:, 0] = 0.02
        actual[:, 1] = 0.12
        actual[:10, 0] = 0.04
        e = errors(q, ref, actual, ref.final_mm * 0.8)
        self.assertAlmostEqual(e["late_force_pct"], -50.0)
        self.assertAlmostEqual(e["late_motion_mm"], 0.02)
        self.assertAlmostEqual(e["relative_field_pct"], 20.0)
        self.assertAlmostEqual(e["ramp_rmse_mn"], 20.0 * np.sqrt(41.0 / 50.0))
        self.assertRaises(ValueError, errors, q, ref, actual[:-1], ref.final_mm)

    def test_calibration_mismatch_and_central_contact_variation(self):
        from scripts.research.spring_checks import projected
        from scripts.research.newton_vbd import Protocol
        from drillbench.studio.spring_mode import calibrated

        p = Protocol(
            dt_ms=2.0, hold_ms=20.0, window_ms=10.0, ramp_ms=20.0, depth_mm=0.1
        )
        c = calibrated("ligament")
        trace, q, err = projected(c, p)
        self.assertEqual(q.shape, c.mode.tissue.rest.shape)
        self.assertLess(err, 1e-9)
        self.assertEqual(len(trace), len(p.path))
        self.assertGreater(trace[-1, 0], 0.0)
        self.assertGreater(trace[-1, 1], 0.05)
        self.assertTrue(
            np.array_equal(
                q[c.mode.tissue.fixed], c.mode.tissue.rest[c.mode.tissue.fixed]
            )
        )

    def test_frozen_table_matches_inputs_without_rerunning_newton(self):
        from drillbench.atlas import BASE
        from scripts.research.patch_reference import protocols, diagnostic
        from dataclasses import asdict
        import hashlib
        import json

        root = BASE / "benchmarks"
        weights = (root / "spring-mode.json").read_bytes()
        models = json.loads(weights)["models"]
        table = json.loads((root / "spring_checks.json").read_text())
        self.assertEqual(table["weights"], hashlib.sha256(weights).hexdigest())
        expected = {
            (name, group, key)
            for name in models
            for group in ("fit", "check", "step")
            for key in protocols(group)
        }
        for row in table["runs"]:
            name, arm, group = row["name"], row["arm"], row["group"]
            expected.remove((name, group, arm))
            ref = row["reference"]
            self.assertEqual(ref["mesh"], models[name]["mesh"])
            self.assertEqual(ref["protocol"], asdict(protocols(group)[arm]))
            self.assertEqual(ref["diagnostic"], diagnostic(ref))
            if group == "fit":
                self.assertEqual(ref["digest"], models[name]["fit"][arm]["digest"])
            self.assertLess(row["projected"]["balance_n"], 1.0e-9)
            for mode in ("legacy", "projected"):
                x = row[mode]
                self.assertAlmostEqual(
                    x["late_force_pct"], 100 * (x["load_n"] / ref["mean"]["load_n"] - 1)
                )
                self.assertAlmostEqual(
                    x["late_motion_mm"],
                    x["displacement_mm"] - ref["mean"]["displacement_mm"],
                )
        self.assertFalse(expected)
