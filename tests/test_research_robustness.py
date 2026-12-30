"""Public stress evidence must retain all blocked combinations."""

from collections import Counter
import unittest
from scripts.research.robustness import design, execute, summarize


class StressEvidence(unittest.TestCase):
    def test_deterministic_matched_lags(self):
        pairs = design()
        self.assertEqual(pairs, design())
        self.assertEqual(
            Counter(d["group"] for d in pairs), dict(nominal=96, tool=60, base=48)
        )
        self.assertEqual(len(set(d["id"] for d in pairs)), len(pairs))
        self.assertEqual(len(set(d["case"] for d in pairs)), 12)

    def test_no_exclusion_of_rejected_or_adverse_runs(self):
        pairs = design()
        job = next(
            d for d in pairs if d["case"] == "005" and d["id"].endswith("tool-5")
        )
        blocked = execute(job)
        self.assertEqual(blocked["reason"], "occupied")
        self.assertEqual(blocked["runs"], [])
        ok = execute(
            next(
                d
                for d in pairs
                if d["case"] == "005" and d["id"].endswith("nominal-rig_goal")
            )
        )
        self.assertEqual([t["lag_ms"] for t in ok["runs"]], [0, 100])
        report = summarize([blocked, ok])
        self.assertEqual(report["scheduled"], 4)
        self.assertEqual(report["rejected"], 2)
        self.assertEqual(report["completed"], 2)
        self.assertEqual(report["plane_crossings"], 2)
        self.assertEqual(report["spills"], 0)
        self.assertLess(report["maximum"]["tracking_mm"]["value"], 0.1)
