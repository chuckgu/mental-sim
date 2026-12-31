"""The geometric readouts are distinct from the policy's declarations."""

import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory


def trial(job, depth, hold, lift, *, done="opened", area=1):
    def tail(x):
        return dict(
            peak_mm=x,
            stopped_mm=x,
            stopped_n=10 * x if x > 0 else 0.0,
            raised_mm=2.0,
            after_settling_n=1.0,
            limited_s=0.0,
        )

    d = dict(
        job=asdict(job),
        deepest_mm=depth,
        opened_mm2=area,
        outcome=done,
        time_s=25.0,
        first_s=21.0 if area else None,
        gaps_s=[24.0 if depth >= gap else None for gap in (0.6, 1.6)],
        peak_n=2.0,
        max_push_mm=0.2,
        worst_read_error_mm=0.1,
        limited_s=0.0,
        surface_error_mm=0.0,
    )
    if done == "opened":
        d.update(hold=tail(hold), lift=tail(lift))
    return d


class ReportTests(unittest.TestCase):
    def test_false_claims_handoffs_and_contact_before_decision_are_separate(self):
        from scripts.research.breath_study import Job
        from scripts.research.breath_report import count, branches

        j = Job("p01.2")
        sample = [
            trial(j, -0.2, 0.8, 0.0, area=0),
            trial(j, 0.62, 1.61, 0.6),
            trial(j, 0.40, 0.61, 0.39),
            trial(j, 0.10, 0.25, 0.12),
            trial(j, 0.18, 0.0, 0.0, done="handoff"),
            trial(j, 1.65, 0.0, 0.0, done="timeout", area=0),
        ]
        c = count(sample)
        self.assertEqual((c["n"], c["declared"], c["false_open"]), (6, 4, 1))
        self.assertEqual((c["handoff"], c["timeout"], c["undeclared_open"]), (1, 1, 1))
        self.assertEqual((c["dura"], c["ligament"]), (2, 1))
        self.assertEqual(c["partial_open"], 3)
        self.assertEqual(c["clear_through_lift"], 2)
        a = branches(sample)
        self.assertEqual(a["n"], 3)
        self.assertEqual(a["at_risk_dura"], 2)
        self.assertEqual(a["hold"]["new_dura"], 1)
        self.assertEqual(a["lift"]["new_dura"], 0)
        self.assertEqual(a["lift_higher_stopped_n"], 0)
        self.assertEqual(a["force_pairs"], 3)
        self.assertEqual(a["hold"]["new_ligament"], 1)

    def test_crossing_during_withdrawal_counts_even_if_clear_when_stopped(self):
        from scripts.research.breath_study import Job
        from scripts.research.breath_report import count, branches

        a = trial(Job("p03.2"), 0.59, 0.6, 0.6)
        a["lift"]["stopped_mm"] = -0.4
        self.assertEqual(count([a])["clear_through_lift"], 0)
        self.assertEqual(branches([a])["lift"]["new_dura"], 1)
        self.assertEqual(branches([a])["lift"]["stopped_dura"], 0)

    def test_resolution_counts_disagreements_in_both_directions(self):
        from scripts.research.breath_report import resolution
        from scripts.research.breath_study import Job

        a, b = [Job(c, 1.1, k=9.27) for c in ("p01.2", "p08.2")]
        c, d = replace(a, grid=6), replace(b, grid=6)
        rows = {
            a: trial(a, 0.61, 0.62, 0.4),
            b: trial(b, 0.51, 0.52, 0.3),
            c: trial(c, 0.49, 0.52, 0.4),
            d: trial(d, 0.8, 0.9, 0.4),
        }
        results = resolution(rows, [d, c])
        self.assertEqual(results["n"], 2)
        self.assertEqual(results["dura_flips"], 2)
        self.assertEqual(results["dura_new"], 1)
        self.assertAlmostEqual(results["max_abs_delta_mm"], 0.29)
        self.assertAlmostEqual(results["mean_delta_mm"], 0.085)
        self.assertEqual(results["false_flips"], 0)

    def test_stop_if_any_case_is_missing_mislabeled_or_nonfinite(self):
        import json
        from scripts.research.breath_report import load
        from scripts.research.breath_study import Job, label

        j = Job("p08.2")
        with TemporaryDirectory() as folder:
            d = Path(folder)
            with self.assertRaises(FileNotFoundError):
                load(d, [j])
            for case, depth in ((replace(j, grid=6), 0.5), (j, float("nan"))):
                (d / (label(j) + ".json")).write_text(
                    json.dumps(trial(case, depth, 0.1, 0.2))
                )
                with self.assertRaises(ValueError):
                    load(d, [j])
            (d / (label(j) + ".json")).write_text(json.dumps(trial(j, 0.4, 0.5, 0.2)))
            self.assertEqual(list(load(d, [j])), [j])

    def test_delays_are_not_averaged_or_interpolated_across_bad_settings(self):
        from scripts.research.breath_report import contiguous_limit

        self.assertIsNone(contiguous_limit([False, True, True, True]))
        self.assertEqual(contiguous_limit([True, False, True, True]), 0.0)
        self.assertEqual(contiguous_limit([True, True, False, False]), 0.1)
        self.assertEqual(contiguous_limit([True] * 4), 0.3)

    def test_all_delay_pairs_and_reference_runs_exist(self):
        from scripts.research.breath_study import GROUPS, design

        groups = {key: set(design(key)) for key in GROUPS}
        self.assertEqual(
            {k: len(v) for k, v in groups.items()},
            dict(primary=300, tracking=1600, grid=72, interval=72, marker_grid=64),
        )
        self.assertEqual(len(set.union(*groups.values())), 2108)
        for key in ("grid", "interval", "marker_grid"):
            for job in groups[key]:
                self.assertIn(
                    replace(job, grid=3, dt=0.002),
                    groups["tracking" if job.delay is not None else "primary"],
                )
        for job in groups["tracking"]:
            self.assertIn(replace(job, predict=not job.predict), groups["tracking"])
            self.assertIn(replace(job, predict=False, delay=None), groups["primary"])

    def test_serialization_preserves_boundary_sides(self):
        from scripts.research.breath_report import serialize
        import json

        levels = [0.6 - 1e-11, 1.6 - 1e-11]
        data = {
            "reference_gaps_mm": [0.6, 1.6],
            "rows": [levels],
            "withdrawal": {"steps_zero_based": {"rows": [levels, levels]}},
            "instant_rows_zero_based": {"rows": [levels]},
        }
        restored = json.loads(serialize(data))
        self.assertEqual(restored, data)

    def test_instant_reaction_replays_every_first_hole_and_no_closed_case(self):
        from scripts.research.breath_report import matches, instant
        from scripts.research.breath_study import Job

        cases = [Job(name, 1.1, k=5.0) for name in ("p01.2", "p03.2", "p05.2")]
        a, b, c = cases
        ref = {
            a: trial(a, 0.65, 0.7, 0.61),
            b: trial(b, -0.2, 0.0, 0.0, area=0),
            c: trial(c, 0.2, 0.4, 0.0, done="handoff"),
        }
        start = {a: trial(a, 0.07, 0.62, 0.08), c: trial(c, 0.1, 0.14, 0.08)}
        for r in start.values():
            r["outcome"] = "first"
        self.assertTrue(matches(ref[a], start[a]))
        self.assertFalse(matches(ref[a], dict(start[a], first_s=21.002)))
        self.assertFalse(matches(ref[a], dict(start[a], deepest_mm=0.66)))
        self.assertFalse(matches(ref[b], start[a]))
        s = instant(ref, start, cases)
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["declared"], 1)
        self.assertEqual(s["hold"]["dura"], 1)
        self.assertEqual(s["lift"]["dura"], 0)
        self.assertEqual(s["lift"]["avoided_before_declaration"], 1)
        with self.assertRaises(KeyError):
            instant(ref, {a: start[a]}, cases)

    def test_failed_exits_count_and_settled_load_needs_arrival(self):
        from scripts.research.breath_report import retreat
        from scripts.research.breath_study import Job

        sample = trial(Job("p01.2", 1.1, k=5.0), 0.3, 0.3, 0.2)
        trial1 = dict(
            goal_mm=7.0,
            raised_mm=7.0,
            arrival_s=1.1,
            exit_s=1.0,
            reentry_s=None,
            end_clearance_mm=0.3,
            peak_n=1.0,
            stopped_n=0.4,
            settled_n=0.1,
            removed_mm3=0.05,
            peak_mm=0.4,
            on_s=1.1,
        )
        blocked = dict(
            trial1,
            arrival_s=None,
            raised_mm=0.9,
            settled_n=None,
            stopped_n=None,
            peak_n=8.2,
            exit_s=None,
            end_clearance_mm=-5.3,
            peak_mm=0.7,
        )
        failed = dict(trial1, reentry_s=2.0)
        table = retreat(
            [
                dict(sample, withdrawals={"out_turn": r})
                for r in (trial1, blocked, failed)
            ],
            "out_turn",
        )
        self.assertEqual(
            (table["n"], table["arrivals"], table["exits"], table["stayed_out"]),
            (3, 2, 2, 1),
        )
        self.assertEqual(table["new_dura"], 1)
        self.assertEqual(table["peak_n"]["max"], 8.2)
        self.assertEqual(table["settled_n"]["max"], 0.1)
        self.assertEqual(table["stopped_count"], 2)

    def test_step_comparison_keeps_the_original_crossing_and_rejects_unpaired_runs(
        self,
    ):
        from scripts.research.breath_report import withdrawal_change
        from scripts.research.breath_study import Job

        def sample(job, before, peak, exit_at, force):
            r = trial(job, before, 0.0, 0.0)
            branch = dict(
                goal_mm=7.1,
                arrival_s=None,
                exit_s=exit_at,
                reentry_s=None,
                peak_mm=peak,
                peak_n=force,
                end_clearance_mm=-3.0 if exit_at is None else 0.1,
            )
            return dict(r, withdrawals=dict(out_still=branch))

        a, b = [Job(c, 1.1, k=5.0) for c in ("p01.2", "p05.2")]
        old = [sample(a, 0.7, 0.8, None, 5.0), sample(b, 0.12, 3.8, 2.5, 260.0)]
        new = [sample(a, 0.7, 0.2, None, 7.0), sample(b, 0.12, -0.1, None, 40.0)]
        changes = withdrawal_change(old, new, "out_still")
        self.assertEqual(changes["n"], 2)
        self.assertEqual(changes["new_dura"], [1, 0])
        self.assertEqual(changes["new_ligament"], [1, 0])
        self.assertEqual(changes["dura_flips"], 1)
        self.assertEqual(changes["stayed_out"], [1, 0])
        self.assertEqual(changes["max_load_delta_n"], 220.0)
        with self.assertRaises(ValueError):
            withdrawal_change(old, new[::-1], "out_still")
        with self.assertRaises(ValueError):
            withdrawal_change(old, new[:1], "out_still")
        new[0]["withdrawals"]["out_still"]["goal_mm"] += 0.01
        with self.assertRaises(ValueError):
            withdrawal_change(old, new, "out_still")

    def test_equal_total_can_hide_different_crossings_with_prediction(self):
        from scripts.research.breath_report import compare_prediction
        from scripts.research.breath_study import Job

        a, b, c = [Job(x, 1.1, 1, 5.0, 0.1) for x in ("p01.2", "p03.2", "p05.2")]
        rows = {}
        for j, old, new in ((a, 0.62, 0.1), (b, 0.4, 0.7), (c, -0.1, 0.1)):
            pred = replace(j, predict=True)
            rows[j] = trial(j, old, old, old, area=int(old > 0))
            rows[pred] = trial(pred, new, new, new)
        pair = compare_prediction(rows, [a, b, c])
        self.assertEqual((pair["hold_last"]["dura"], pair["predict"]["dura"]), (1, 1))
        self.assertEqual(pair["dura"], {"prevented": 1, "introduced": 1})
        self.assertEqual(pair["false_open"], {"prevented": 1, "introduced": 0})
        del rows[replace(a, predict=True)]
        with self.assertRaises(KeyError):
            compare_prediction(rows, [a, b, c])

    def test_published_marker_and_oracle_rows_reproduce_the_geometric_counts(self):
        import json
        from scripts.research.breath_study import GROUPS, design

        archive = json.loads(
            (
                Path(__file__).resolve().parents[1] / "benchmarks" / "breath.json"
            ).read_text()
        )
        self.assertEqual(archive["controller"], "relative-feed/1")
        jobs = [j for g in GROUPS for j in design(g)]
        table = [
            dict(zip(archive["columns"], row, strict=True)) for row in archive["rows"]
        ]
        for job, row in zip(jobs, table, strict=True):
            self.assertEqual(asdict(job), {k: row[k] for k in asdict(job)})
        oracle = archive["instant_rows_zero_based"]
        early = {
            v[0]: dict(zip(oracle["columns"], v, strict=True)) for v in oracle["rows"]
        }
        self.assertEqual(
            set(early),
            {
                i
                for i in range(archive["groups"]["primary"])
                if table[i]["opened_mm2"] > 0
            },
        )
        for i, row in early.items():
            self.assertEqual(table[i]["first_s"], row["first_s"])
        self.assertEqual(len(early), 241)
        self.assertEqual(sum(table[i]["deepest_mm"] >= 0.6 for i in early), 104)
        for act in ("hold", "lift"):
            self.assertTrue(
                all(
                    max(t["deepest_mm"], t[f"{act}.peak_mm"]) < 0.6
                    for t in early.values()
                )
            )
        for pair in archive["paired_tracking"]["lags"]:
            for label, enabled in (("hold_last", False), ("predict", True)):
                group = [
                    t
                    for t in table
                    if t["size"] > 0
                    and t["grid"] == 3
                    and t["delay"] == pair["delay"]
                    and t["predict"] == enabled
                ]
                self.assertEqual(len(group), 192)
                self.assertEqual(
                    pair[label]["dura"], sum(t["deepest_mm"] >= 0.6 for t in group)
                )
                self.assertEqual(
                    pair[label]["false_open"],
                    sum(
                        t["outcome"] == "opened" and t["opened_mm2"] == 0 for t in group
                    ),
                )
