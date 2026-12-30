"""The contact ledger distinguishes a seated tube from fluid-only aspiration."""

from unittest import TestCase


class Exposure(TestCase):
    def test_measure_pressure_contact_release_and_counterfactual(self):
        from scripts.research.aspiration_study import Case, run

        x = run(Case("dura", 0.05, -80.0), duration=0.02, release=0.04)
        self.assertTrue(x["contact"])
        self.assertEqual(x["events"], 1)
        self.assertLess(x["hold_suction_ml"], x["fixed_suction_ml"])
        self.assertGreater(x["peak_reaction_mn"], 0.0)
        self.assertLess(x["opening_end"], x["opening_start"])
        self.assertGreaterEqual(x["detach_ms"], 0.0)
        self.assertLess(x["water_error_ml"], 1.0e-10)
        self.assertLess(x["force_error_n"], 1.0e-8)
        self.assertLessEqual(x["contact_ms"], 20.5)
        self.assertFalse(x["extrapolated"])
        for v in (0.05, 0.15, 0.35):
            y = run(Case("nerve", v, None), duration=0.0025, release=0.005)
            self.assertFalse(y["contact"])
            self.assertIsNone(y["onset_ms"])
            self.assertIsNone(y["detach_ms"])
            self.assertEqual(y["events"], 0)
            self.assertEqual(y["peak_reaction_mn"], 0.0)
            self.assertAlmostEqual(y["hold_suction_ml"], 0.0)

    def test_predeclared_factorial_and_paired_changes(self):
        from scripts.research.aspiration_study import design

        arms = list(design())
        self.assertEqual(len(set(arms)), len(arms))
        self.assertEqual(len(arms), 96 * 3)
        for arm in arms:
            peers = [c for c in arms if c.base == arm.base]
            self.assertEqual(
                {(x.dt_us, x.quadrature) for x in peers}, {(250, 1), (125, 1), (250, 2)}
            )

    def test_checked_archive_preserves_pairs_events_and_closed_controls(self):
        from dataclasses import asdict
        from pathlib import Path
        import json
        from scripts.research.aspiration_study import check, design, ENGINE, TASK

        path = Path(__file__).resolve().parents[1] / "benchmarks" / "aspiration.json"
        data = json.loads(path.read_text())
        self.assertEqual((data["task"], data["engine"]), (TASK, ENGINE))
        cases = data["cases"]
        for row, m in zip(cases, design(), strict=True):
            self.assertEqual(row["case"], asdict(m))
            check(row, m)
        self.assertEqual(sum(r["contact"] for r in cases[::3]), 36)
        for r, x, y in zip(cases[::3], cases[1::3], cases[2::3], strict=True):
            self.assertEqual(r["contact"], x["contact"])
            self.assertEqual(r["contact"], y["contact"])
        self.assertTrue(any(r["events"] > 1 for r in cases))
        self.assertTrue(
            any(r["contact"] and not r["attached_before_close"] for r in cases)
        )
        closed = next(iter(design()))
        for changes in (
            dict(events=1),
            dict(contact=True),
            dict(hold_suction_ml=0.1),
            dict(force_error_n=float("nan")),
            dict(overlap_mm=0.01),
            dict(hold_reaction_mn=2),
            dict(water_error_ml=0.2),
        ):
            self.assertRaises(ValueError, check, {**cases[0], **changes}, closed)
