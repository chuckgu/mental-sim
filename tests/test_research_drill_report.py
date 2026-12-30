"""The coarse envelope includes all powered cases and no refinement or control."""

from dataclasses import replace
from unittest import TestCase
from scripts.research import drill_series as s, drill_report as report


def result(c):
    rows = []
    for d in (2.0, 1.0, 0.5):
        temp = 37.0 if c.control else 36.0 + c.share / 2.0 - d
        late = temp > 47
        rows.append(
            dict(
                target_mm=d,
                at_s=10.0,
                canal_c=temp,
                above_43_s=2.1 if temp > 43 else 0.0,
                above_47_s=1.0 if late else 0.0,
                open_43=late,
                open_47=False,
                peak_s=10.1,
                fluid_c=30.0,
                cutting=dict(canal_c=temp - 1.0),
                end=dict(error_j=-0.1, water_error_j=0.02, bone_error_j=0.05),
            )
        )
    return rows


class Aggregate(TestCase):
    def test_report_all_conditions_and_right_censoring(self):
        cases = {c: result(c) for c in s.primary()}
        for c in s.refine(s.selection(cases)):
            cases[c] = result(c)
            for r in cases[c]:
                r["canal_c"] = 1000.0
        stats = report.envelopes(cases)
        self.assertEqual(len(stats), 18)
        for row in stats:
            count = 3 if row["medium"] == "air" else 36
            self.assertEqual(row["cases"], count)
            self.assertEqual(row["open_43"], count // 3)
            self.assertEqual(row["open_47"], 0)
            self.assertEqual(row["canal_c"][1], 51.0 - row["target_mm"])
            self.assertEqual(row["canal_c"][0], 38.5 - row["target_mm"])
            self.assertEqual(row["above_47_s"], [0.0, 1.0])

    def test_compare_only_matched_coefficients(self):
        cases = {c: result(c) for c in s.primary()}
        chosen = s.selection(cases)
        for c in s.refine(chosen):
            cases[c] = result(c)
            for r in cases[c]:
                r["canal_c"] += (1 if c.n == 6 else 0) - (3 if c.ms == 1 else 0)
        rows = report.differences(cases, chosen)
        self.assertEqual(len(rows), 3 * 4 * 12)
        for row in rows:
            self.assertEqual(row["canal_c"], 1 if row["axis"] == "grid" else -3)
        del cases[replace(chosen[0], n=6, ms=1)]
        with self.assertRaises(ValueError):
            report.differences(cases, chosen)

    def test_a_bad_record_cannot_be_made_good_by_a_matching_average(self):
        cases = {c: result(c) for c in s.primary()}
        del cases[s.primary()[-1]]
        with self.assertRaises(ValueError):
            report.envelopes(cases)

    def test_offline_reader_does_not_initialize_warp(self):
        import subprocess
        import sys
        from pathlib import Path

        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import scripts.research.drill_report; assert 'warp' not in sys.modules",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_readback_has_to_reproduce_case_selection_and_both_balances(self):
        from dataclasses import asdict
        from tests.test_research_drill_series import toy_record, film_data

        w = film_data()
        tape = toy_record()
        archive = [
            dict(
                engine=s.work.SECOND[0],
                task=s.work.SECOND[1],
                burr=t,
                n=n,
                controller_ms=dt,
                stops=[asdict(a) for a in tape.stops],
            )
            for t, n, dt in s.work.streams()
        ]
        # Use a tiny coupon and both time scales. Refinement arms have
        # identical streams here to isolate the comparison and audit.
        cache = {}

        def run(c):
            main = replace(c, n=3, ms=2, tool="fluted")
            if main not in cache:
                cache[main] = s.solve(tape, main, s.prescribe(main, w))
            return cache[main]

        rows = {c: run(c) for c in s.primary()}
        chosen = s.selection(rows)
        rows.update({c: run(c) for c in s.refine(chosen)})
        bundle = dict(
            profile=s.identify(w, archive),
            selected=[c.label for c in chosen],
            rows=[dict(case=asdict(c), branches=r) for c, r in rows.items()],
        )
        results = report.results(bundle, w, archive)
        self.assertEqual(results["balances"], 6 * len(rows))
        self.assertTrue(all(row["canal_c"] == 0 for row in results["differences"]))
        with self.assertRaises(ValueError):
            report.validate(dict(bundle, selected=bundle["selected"][:-1]), w, archive)
        packet = bundle["rows"][0]
        packet["branches"][0]["end"]["tool_j"] += 0.001
        with self.assertRaises(ValueError):
            report.validate(bundle, w, archive)


class BoundaryPairs(TestCase):
    def test_only_one_coefficient_changes_per_pair(self):
        cases = {c: result(c) for c in s.primary()}
        for c, rows in cases.items():
            for r in rows:
                r["canal_c"] += (
                    3.0 * (c.medium == "still")
                    - c.spin / 10
                    + c.after / 100
                    + c.release / 50
                )
        for c in s.refine(s.selection(cases)):
            cases[c] = result(c)
            for r in cases[c]:
                r["canal_c"] = 1000.0
        table = report.boundary_effects(cases)
        self.assertEqual(len(table), 60)
        for r in table:
            name = r["parameter"]
            self.assertEqual(
                r["cases"],
                {
                    "medium": 36,
                    "spin": 12,
                    "after": 18,
                    "share": 1 if r["medium"] == "air" else 12,
                    "release": 18,
                }[name],
            )
            expected = {
                "medium": 3.0,
                "spin": -9.0,
                "after": 0.45,
                "share": 12.5,
                "release": 1.0,
            }[name]
            for value in r["canal_c"]:
                self.assertAlmostEqual(value, expected)
            self.assertIn(r["target_mm"], s.LEVELS)
            if name == "medium":
                self.assertEqual((r["left"], r["right"]), ("flow", "still"))
            self.assertEqual(r["cooler"] if expected < 0 else r["warmer"], r["cases"])

    def test_gains_and_losses_are_not_netted(self):
        cases = {c: result(c) for c in s.primary()}
        r = s.base("fluted", "still")
        b = replace(r, release=50)
        for a, value in (
            (r, 44.0),
            (b, 42.0),
            (replace(r, medium="flow"), 42.0),
            (replace(b, medium="flow"), 44.0),
        ):
            cases[a][0]["canal_c"] = value
        table = report.boundary_effects(cases)
        test = next(
            x
            for x in table
            if x["parameter"] == "medium"
            and x["tool"] == "fluted"
            and x["target_mm"] == 2.0
        )
        self.assertEqual((test["gained_43"], test["lost_43"]), (1, 1))
        self.assertEqual(test["canal_c"], [-2.0, 2.0])
        cases[r][0]["target_mm"] = 1.0
        with self.assertRaises(ValueError):
            report.boundary_effects(cases)
