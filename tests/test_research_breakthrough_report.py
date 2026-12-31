"""Only the evaluation pair enters the research result."""

import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np


def spec():
    return dict(
        chosen=0,
        procedures=[
            dict(
                marker=bool(i),
                selected="power",
                settings=dict(power=dict(signal="rise4", threshold=t), map=None),
            )
            for i, t in enumerate((2.0, 0.9))
        ],
    )


def packet():
    from scripts.research.laminotomy_policy import ALONG

    a = np.zeros((500, 7))
    a[:, :2] = np.linspace(-1.5, 1.5, 500).reshape(-1, 1) * ALONG
    a[480:, 6] = 3
    depth = np.linspace(-0.2, -0.02, 500)
    return dict(arm=a, marker_mm=-np.arange(31) / 30, depth_mm=depth, peak_mm=depth)


def facts(**changes):
    return dict(
        dict(
            first_s=0.96,
            first_depth_mm=-0.08,
            first_dura_s=None,
            time_s=1.0,
            thin_s=0.95,
            deepest_mm=-0.02,
            opened_mm2=1 / 9,
            outcome="opened",
        ),
        **changes,
    )


def immediate(**changes):
    return dict(
        dict(
            first_s=0.96,
            opened_mm2=1 / 9,
            deepest_mm=-0.08,
            **{"lift.peak_mm": -0.07, "lift.raised_mm": 1.98},
        ),
        **changes,
    )


def fork(**changes):
    return dict(
        dict(
            sample=480,
            action_s=1.0,
            opened_s=0.96,
            pre_peak_mm=-0.02,
            peak_mm=0.03,
            pre_mm2=1 / 9,
            post_mm2=0.222,
            raised_mm=1.98,
            first_dura_s=None,
        ),
        **changes,
    )


class Paired(unittest.TestCase):
    def test_frozen_marker_effect_and_filtered_signal_do_not_change_its_threshold(self):
        from scripts.research.breakthrough_report import alarms

        data = packet()
        a = alarms(spec(), facts(), data, 6.0)
        # threshold 2.0. A 3 W step reaches 3 at once. At 1 mm/s recession
        # the unchanged 2.0 threshold fails, but a refitted 0.9 would pass.
        self.assertEqual(a["arm.power"]["post"]["sample"], 480)
        self.assertEqual(a["marker.power"]["post"]["sample"], 480)
        self.assertIsNone(a["arm.with_marker"]["post"])
        self.assertIsNone(a["chosen.smooth"]["post"])
        self.assertNotIn("arm.map", a)
        self.assertEqual(a["layer"]["post"]["sample"], 499)
        np.testing.assert_array_equal(data["arm"], packet()["arm"])

    def test_referee_cannot_change_sensor_time_when_a_hole_label_moves(self):
        from scripts.research.breakthrough_report import alarms

        got = []
        for meta in (
            facts(),
            facts(first_s=None, first_depth_mm=None, thin_s=None),
            facts(first_s=0.99, thin_s=0.95),
        ):
            a = alarms(spec(), meta, packet(), 6.0)["arm.power"]
            got.append(a["post"]["sample"] if a["post"] else a["false"][0][0])
        self.assertEqual(got, [480] * 3)

    def test_instant_reaction_requires_exactly_the_same_opening(self):
        from scripts.research.breakthrough_report import oracle

        self.assertFalse(oracle(facts(), immediate())["contact"])
        for wrong in (
            immediate(first_s=0.962),
            immediate(opened_mm2=0),
            immediate(deepest_mm=0.13),
            None,
        ):
            with self.assertRaises(ValueError):
                oracle(facts(), wrong)
        closed = facts(first_s=None, first_depth_mm=None)
        self.assertIsNone(oracle(closed, None))
        with self.assertRaises(ValueError):
            oracle(closed, immediate())

    def test_reject_any_divergence_at_the_split(self):
        from scripts.research.breakthrough_report import check_lift

        baseline = {"lift.peak_mm": 0.03, "lift.raised_mm": 1.98}
        check_lift(facts(), packet(), baseline, fork())
        for change in (
            dict(pre_peak_mm=0.05),
            dict(opened_s=None),
            dict(pre_mm2=0.0),
            dict(post_mm2=0.01),
            dict(peak_mm=0.11),
            dict(raised_mm=1.5),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_lift(facts(), packet(), baseline, fork(**change))

    def test_paired_rates_are_not_improved_by_dropping_unopened_runs(self):
        from scripts.research.breakthrough_report import mechanics, oracle
        from scripts.research.breakthrough_score import response

        past = {"lift.peak_mm": 0.03, "lift.raised_mm": 2.0}
        closed = facts(first_s=None, first_depth_mm=None, opened_mm2=0.0)
        ref = [response(facts(), past, None), response(closed, past, None)]
        self.assertEqual(mechanics(ref)["n"], 2)
        self.assertEqual(mechanics(ref)["opened"], 1)
        self.assertEqual(mechanics(ref)["open_clear"], 1)
        self.assertEqual(mechanics(ref)["premature"], 1)
        self.assertEqual(mechanics(ref)["target_area"], 0)
        early = [oracle(facts(), immediate()), oracle(closed, None)]
        self.assertEqual(mechanics(early)["n"], 1)
        self.assertEqual(mechanics(early)["open_clear"], 1)

    def test_running_after_a_false_trigger_is_not_a_physical_recovery(self):
        from scripts.research.breakthrough_report import mechanics
        from scripts.research.breakthrough_score import response

        branch = response(
            facts(), {}, fork(sample=74, action_s=0.2, opened_s=0.226, pre_mm2=0.0)
        )
        result = mechanics([branch])
        self.assertEqual(result["opened"], 0)
        self.assertEqual(result["open_clear"], 0)
        self.assertEqual(result["unsealed_on_lift"], 1)

    def test_public_report_refuses_development_trials_before_loading_anything(self):
        from scripts.research.breakthrough_report import collect
        from scripts.research.breakthrough_trace import selected

        test = selected("evaluate")
        for jobs in (test[:-1], test[::-1], selected("develop"), test + [test[0]]):
            with patch("scripts.research.breakthrough_report.rules") as rules:
                with self.assertRaises(ValueError):
                    collect(Path("."), jobs)
                rules.assert_not_called()

    def test_individual_pair_and_summary_roundtrip_through_public_json(self):
        import json
        from types import SimpleNamespace
        from scripts.research.breakthrough_report import trial, totals

        item = SimpleNamespace(case="dummy", size=1.1, k=5.0, phase=0)
        given = facts(
            branches=dict(arm=fork(), marker=fork()), power_seed=1050, first_dura_s=None
        )
        with patch(
            "scripts.research.breakthrough_report.practice_cases",
            return_value={"dummy": SimpleNamespace(thickness_mm=6.0)},
        ):
            row = trial(
                item,
                18,
                {"lift.peak_mm": 0.03, "lift.raised_mm": 1.98},
                immediate(),
                given,
                packet(),
                spec(),
            )
        summary = totals([row], row["alarms"].keys())
        saved = json.loads(json.dumps([row, summary], allow_nan=False))
        self.assertEqual(saved[1]["openings"], 1)
        self.assertEqual(saved[1]["signals"]["arm.power"]["first_timely"], 1)
        self.assertEqual(saved[1]["responses"]["arm"]["open_clear"], 1)
        self.assertEqual(saved[1]["paired_openings"]["instant"]["n"], 1)
        self.assertFalse(saved[0]["responses"]["marker"]["fallback"])

    def test_a_local_half_load_example_is_scored_even_if_no_map_rule_qualified(self):
        from scripts.research.breakthrough_report import alarms
        from scripts.research.laminotomy_policy import ALONG

        data = packet()
        a = data["arm"]
        a[:250, :2] = np.linspace(-1.5, 1.5, 250).reshape(-1, 1) * ALONG
        a[250:, :2] = a[:250, :2][::-1]
        a[:, 5] = 1
        a[320:, 5] = 0.3
        result = alarms(spec(), facts(), data, 6.0)
        self.assertNotIn("arm.map", result)
        self.assertEqual(len(result["map.half"]["false"]), 1)
        self.assertEqual(result["map.half"]["false"][0][0], 327)
