"""Check the published synthetic controls from individual records on any host."""

from pathlib import Path
import json
from unittest import TestCase

from scripts.research.wash_series import Case, design, check, PHASES, GATES, additions
from scripts.research.wash_replication import _references


DATA = Path(__file__).resolve().parents[1] / "benchmarks"


class PublishedWash(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads((DATA / "lavage_controls.json").read_text())
        cls.audit = json.loads((DATA / "lavage_recovery80.json").read_text())

    def test_all_controls_and_device_checks(self):
        c = self.study
        self.assertEqual(c["profile"]["task"], "l4-lavage/3")
        self.assertEqual(c["profile"]["settings"]["max_extinction_mm2"], 0.0086)
        self.assertEqual((c["attempts"], c["extra_attempts"]), (200, 0))
        refs = _references(c, c["profile"])
        self.assertEqual(len(refs), 30)
        self.assertEqual(sum(bool(v[1]) for v in refs.values()), 2)
        rows = {}
        for cell in c["cells"]:
            self.assertEqual(cell["offset_us"], [1000 * i for i in PHASES])
            a = cell["measurements"]
            for i, record in zip(PHASES, a, strict=True):
                case = Case(
                    cell["path"], cell["n"], cell["choice"], i, cell["withdraw"]
                )
                self.assertNotIn(case, rows)
                self.assertTrue(
                    record["prefix"] and record["history"] and record["series_digest"]
                )
                rows[case] = record
            for name in GATES:
                delta = sum((r["half_" + name] - r[name]) * 100 for r in a) / len(a)
                self.assertAlmostEqual(
                    cell["first_pass"][name]["delta_pp"]["mean"], delta, places=10
                )
                self.assertLessEqual(abs(delta), 2)
        self.assertEqual(rows.keys(), set(design("controls")))
        check("controls", rows)
        self.assertEqual(additions(rows), [])

    def test_budget_and_recovery_with_all_censored_attempts(self):
        counts = [0, 0]
        successes = [0, 0]
        for c in self.study["cells"]:
            for m in c["measurements"]:
                w = m["water_ml"]
                self.assertAlmostEqual(
                    (w["portal"] + w["aspirated"]) / w["inlet"], 1, delta=1e-6
                )
                for name in ("mineral_mm3", "marrow_mm3"):
                    a = m[name]
                    total = sum(
                        a[k] for k in ("suspended", "deposited", "aspirated", "exited")
                    )
                    self.assertAlmostEqual(total / a["released"], 1, delta=1e-6)
                for i, k in enumerate(("after_clear_s", "after_clear_s_q1")):
                    counts[i] += c["withdraw"]
                    if m[k] is not None and not m["failure"]:
                        self.assertTrue(c["withdraw"])
                        successes[i] += 1
        self.assertEqual(counts, [100, 100])
        self.assertEqual(successes, [0, 7])
        self.assertEqual(self.audit["threshold"], 0.8)
        self.assertEqual(self.audit["audit"]["samples"], 30600)
        for k, n in [("q2", 10), ("q1", 17)]:
            rows = [c[k]["after_clear_s"] for c in self.audit["results"]]
            self.assertEqual(sum(r["attempts"] for r in rows), 200)
            self.assertEqual(sum(r["recovered"] for r in rows), n)
