"""One disagreement triggers a diagnostic, never a replacement score."""

from unittest import TestCase


class Resolution(TestCase):
    def test_disagreement_is_selected_from_every_nominal_pair(self):
        import json
        from pathlib import Path
        from scripts.research.aspiration_boundary import select

        p = (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "surface-aspiration.json"
        )
        records = json.loads(p.read_text())["cases"]
        changed = select(records)
        self.assertEqual(changed, [("dura", 0.15, 0.0)])
        records[-1]["contact"] = True
        self.assertEqual(
            select(records), [("dura", 0.15, 0.0), ("muscle", 0.35, -120.0)]
        )
        self.assertRaises(ValueError, select, records[:-1])

    def test_clock_resolution_keeps_the_same_hold_and_release(self):
        from scripts.research.aspiration_boundary import cases

        a = list(cases([("dura", 0.15, 0.0)]))
        self.assertEqual(len(a), 12)
        self.assertEqual({r.dt_us for r in a}, {250, 125, 62.5, 31.25, 15.625, 7.8125})
        self.assertEqual({r.quadrature for r in a}, {1, 2})
        self.assertTrue(all(100000 % r.dt_us == 0.0 for r in a))

    def test_crossed_repetitions_keep_absolute_tube_height(self):
        from scripts.research.aspiration_boundary import cases, crossed
        from drillbench.studio.surface_modes import TissueSurface

        runs = list(cases([("dura", 0.15, 0.0)]))
        matched = list(crossed([("dura", 0.15, 0.0)]))
        self.assertEqual(len(matched), len(runs))
        h = {i: TissueSurface("dura", quadrature=i).top for i in (1, 2)}
        self.assertGreater(abs(h[1] - h[2]), 0.003)
        for a, b in zip(runs, matched, strict=True):
            self.assertNotEqual(a.quadrature, b.quadrature)
            self.assertAlmostEqual(
                h[a.quadrature] + a.clearance_mm,
                h[b.quadrature] + b.clearance_mm,
                places=13,
            )
            self.assertEqual((a.dt_us, a.vacuum_mmhg), (b.dt_us, b.vacuum_mmhg))

    def test_last_refinement_reversal_adds_both_physical_heights_together(self):
        from scripts.research.aspiration_boundary import refinement

        trials = list(refinement([("dura", 0.15, 0.0)]))
        self.assertEqual(len(trials), 12)
        self.assertEqual({r.dt_us for r in trials}, {3.90625, 1.953125, 0.9765625})
        for q in (1, 2):
            for dt in (3.90625, 1.953125, 0.9765625):
                g = [
                    r.clearance_mm
                    for r in trials
                    if r.dt_us == dt and r.quadrature == q
                ]
                self.assertEqual(len(g), 2)
                self.assertGreater(abs(g[1] - g[0]), 0.003)

    def test_archive_contains_each_disagreement_at_both_physical_heights(self):
        import json
        from hashlib import sha256
        from pathlib import Path
        from scripts.research.aspiration_study import check
        from scripts.research.aspiration_boundary import (
            cases,
            crossed,
            refinement,
            select,
        )

        data = Path(__file__).resolve().parents[1] / "benchmarks"
        original = (data / "surface-aspiration.json").read_bytes()
        result = json.loads((data / "aspiration-boundary.json").read_text())
        self.assertEqual(result["source"], sha256(original).hexdigest())
        self.assertEqual(result["schema"], "drillbench.approach-time/1")
        keys = select(json.loads(original)["cases"])
        for label, func in [
            ("cases", cases),
            ("crossed", crossed),
            ("finer", refinement),
        ]:
            for case, row in zip(func(keys), result[label], strict=True):
                check(row, case, surface=True)
        # Finer runs are retained even if the count of separate contacts changes.
        self.assertEqual(len(result["finer"]), 12)
