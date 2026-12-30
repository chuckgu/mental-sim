"""Paired predictions must depend only on archived loads and geometry."""

from unittest import TestCase
import copy


class Study(TestCase):
    def test_unloaded_and_invalid_record(self):
        from scripts.research.surface_study import predict
        from drillbench.studio.surface_modes import TissueSurface

        s = TissueSurface("ligament")
        r = dict(
            case=dict(name="ligament", vacuum_mmhg=-20.0),
            pressure_mmhg=20.0,
            applied_mn=0.0,
            nodal_mn=[],
            modal=dict(plane_mm=s.top + 0.35),
        )
        p = predict(r, s)
        self.assertFalse(p["contact"])
        self.assertEqual(p["opening"], 1.0)
        self.assertGreater(p["rate_ml_min"], 0.0)
        self.assertAlmostEqual(p["gap_mm"], 0.35)
        q = copy.deepcopy(r)
        q["deformed"] = dict(rate_ml_min=399.0)
        self.assertEqual(p, predict(q, s))
        q["nodal_mn"] = [[1, 0.5]]
        self.assertRaises(ValueError, predict, q, s)
        q["nodal_mn"] = []
        q["applied_mn"] = 0.5
        self.assertRaises(ValueError, predict, q, s)

    def test_match_all_settings_before_aggregating(self):
        from scripts.research.surface_study import compare

        self.assertRaises(ValueError, compare, [])
        self.assertRaises(ValueError, compare, [dict(case=dict(name="nerve"))] * 96)

    def test_archived_replay_both_resolutions_and_worse_examples(self):
        from pathlib import Path
        from scripts.research.surface_study import compare, differences
        from hashlib import sha256
        import json
        import numpy as np

        root = Path(__file__).resolve().parents[1] / "benchmarks"
        raw = (root / "rim.json").read_bytes()
        source = json.loads(raw)["cases"]
        stored = json.loads((root / "surface-check.json").read_text())
        self.assertEqual(stored["source"], sha256(raw).hexdigest())
        actual = compare(source)
        for x, y in zip(stored["cases"], actual, strict=True):
            for key in ("surface", "fine_surface"):
                self.assertEqual(x[key]["contact"], y[key]["contact"])
                for field in ("gap_mm", "opening", "rim_mn", "rate_ml_min"):
                    self.assertAlmostEqual(x[key][field], y[key][field], delta=1e-7)
        for q in (1, 2):
            delta = list(differences(source, actual, q))
            self.assertEqual(sum(r["missed_contact"] for r in delta), 0)
            active = [d for d in delta if d["applied"]]
            self.assertEqual(len(active), 60)
            units = ["rim_mn", "opening", "rate_ml_min"]
            for k in units:
                first = np.array([v["original"][k] for v in active])
                now = np.array([v["surface"][k] for v in active])
                self.assertLess(now.mean(), first.mean())
                self.assertLess(now.max(), first.max())
                self.assertTrue(np.any(now > first + 1e-7))
