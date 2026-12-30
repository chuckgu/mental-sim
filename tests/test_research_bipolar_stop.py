"""Early source invalidation cannot silently become a complete comparison."""

import copy
import json
from pathlib import Path
from unittest import TestCase


class Partial(TestCase):
    def setUp(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "bipolar-exponential.json"
        )
        self.data = json.loads(path.read_text())

    def test_full_report_still_requires_all_conditions(self):
        from scripts.research.bipolar_results import report
        from scripts.research.bipolar_stop import verify

        summary = verify(self.data)
        self.assertEqual(summary["completed"], 9)
        self.assertEqual(summary["pending"], 71)
        self.assertEqual(summary["paired"], 1)
        self.assertLess(summary["errors"]["heat_relative"], 1e-6)
        with self.assertRaisesRegex(ValueError, "80"):
            report(self.data)

    def test_cannot_select_a_favourable_subset_or_keep_private_traces(self):
        from scripts.research.bipolar_stop import verify

        for choice in ("omit", "swap", "trace", "add", "energy", "time"):
            data = copy.deepcopy(self.data)
            rows = data["cases"]
            if choice == "omit":
                rows.pop(1)
            elif choice == "swap":
                rows[1], rows[3] = rows[3], rows[1]
            elif choice == "trace":
                rows[0]["trace"] = []
            elif choice == "add":
                rows.append(rows[-1])
            elif choice == "time":
                data["stop"]["utc"] = "2026-12-30T07:42:44+00:00"
            else:
                rows[0]["summary"]["decision"]["energy"]["solid_vapor_j"] += 0.1
            with self.assertRaises(ValueError):
                verify(data)
