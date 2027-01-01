"""Teacher-forced selection never uses an evaluation patient or a future report."""

import unittest

import numpy as np

from . import features as f, validation as v
from .test_dataset import motion, REPORT


MOVE = f.action(motion(1))
FINISH = f.action(REPORT)
OTHER = f.action(
    {"report": {"outcome": "opened", "tissue": "ligament", "bleeding": "dry"}}
)


def trace(n, at=None, report=FINISH):
    a = np.tile(MOVE, (n, 1))
    if at is not None:
        a[at] = report
    return a


class Reports(unittest.TestCase):
    def test_first_report_only_and_two_seconds_inclusive(self):
        ref = trace(41, 40)
        pred = trace(41, 20)
        item = v.trial(ref, pred)
        self.assertTrue(item["match"])
        self.assertEqual(item["delta_s"], -2)
        self.assertFalse(item["early"])
        pred[19] = FINISH
        pred[40] = FINISH
        item = v.trial(ref, pred)
        self.assertEqual(item["delta_s"], -2.1)
        self.assertTrue(item["early"])
        self.assertFalse(item["match"])
        self.assertGreater(item["motion_error"], 0)

    def test_incorrect_report_or_missing_teacher_is_not_a_pass(self):
        ref = trace(41, 40)
        pred = trace(41, 40, OTHER)
        self.assertTrue(v.trial(ref, pred)["timely"])
        shift = v.metrics(
            [
                v.trial(ref, trace(41, 20)),
                v.trial(ref, pred),
                v.trial(ref, trace(41, 19)),
                v.trial(ref, trace(41)),
            ]
        )
        self.assertEqual(shift["before"], 2)
        self.assertEqual(shift["early"], 1)
        self.assertEqual(shift["wrong"], 1)
        self.assertEqual(shift["missing"], 1)
        self.assertEqual(shift["matched"], 1)
        self.assertFalse(v.trial(ref, pred)["match"])
        self.assertTrue(v.trial(ref, trace(41))["missing"])
        self.assertFalse(v.trial(trace(41), trace(41))["match"])
        self.assertTrue(v.trial(trace(41), pred)["early"])
        with self.assertRaises(ValueError):
            v.trial(trace(10, 3), trace(10))

    def test_five_seconds_remain_at_one_tick_early_but_not_two(self):
        def early(wait, lead):
            ref = trace(wait + 6, wait + 5, OTHER)
            ref[5:-1, 10:12] = 0
            result = ref.copy()
            result[-1 - lead] = OTHER
            return v.trial(ref, result)

        ok, short, dry = early(51, 1), early(51, 2), early(120, 20)
        self.assertEqual(ok["teacher_shut_s"], 5.1)
        self.assertEqual(ok["shut_at_first_s"], 5.0)
        self.assertEqual(short["shut_at_first_s"], 4.9)
        self.assertEqual(dry["shut_at_first_s"], 10.0)
        totals = v.metrics([ok, short, dry])
        self.assertEqual(totals["before_within"], 3)
        self.assertEqual(totals["short_if_early"], 1)
        self.assertEqual(totals["matched"], 3)
        self.assertIsNone(v.trial(trace(30, 29), trace(30, 27))["teacher_shut_s"])

    def test_patient_weighting_and_motion_error_use_decoded_controls(self):
        a = trace(11, 10)
        b = trace(61, 60)
        c = b.copy()
        c[:-1, 4] -= 3.5
        c[:-1, 10] = 0.55  # stays open
        scored = v.metrics([v.trial(a, a), v.trial(b, c)])
        self.assertAlmostEqual(scored["motion_error"], 0.5 / 13 / 2)
        self.assertAlmostEqual(scored["score"], 0.5 / 13 / 4)
        self.assertEqual(scored["matched"], 2)
        self.assertFalse(v.passes(scored))

    def test_report_gate_is_about_timing_only_with_eight_of_ten_inclusive(self):
        t = trace(51, 50)
        exact = v.trial(t, t)
        wrong = v.trial(t, trace(51, 30, OTHER))
        early = v.trial(t, trace(51, 29))
        absent = v.trial(t, trace(51))
        # Eight on time with completely wrong contents pass the timing test,
        # and still receive the original command/contents selection penalty.
        observed = v.metrics([wrong] * 8 + [early, absent])
        self.assertTrue(v.passes(observed))
        self.assertEqual(observed["timely"], 8)
        self.assertEqual(observed["matched"], 0)
        self.assertGreaterEqual(observed["score"], 0.5)
        self.assertEqual(observed["before"], 9)
        self.assertEqual(observed["max_lead_s"], 2.1)
        self.assertEqual(observed["early"], 1)
        self.assertEqual(observed["missing"], 1)
        self.assertEqual(observed["wrong"], 8)
        self.assertFalse(v.passes(v.metrics([exact] * 7 + [early, absent, absent])))
        self.assertFalse(v.passes(v.metrics([exact] * 9)))
        self.assertTrue(v.passes(v.metrics([exact] * 10)))
        self.assertIsNone(v.metrics([exact] * 10)["max_lead_s"])

    def test_lead_inside_tolerance_is_counted_and_content_scored_separately(self):
        ref = trace(51, 50)
        test = v.metrics(
            [
                v.trial(ref, trace(51, 49)),
                v.trial(ref, trace(51, 45, OTHER)),
                v.trial(ref, trace(51, 29)),
            ]
        )
        self.assertEqual(test["max_lead_s"], 2.1)
        self.assertEqual(test["before"], 3)
        self.assertEqual(test["before_within"], 2)
        self.assertEqual(test["content_correct"], 2)
        self.assertEqual(test["matched"], 1)

    def test_keep_exact_minimum_and_earliest_tie_for_both_budgets(self):
        for limit in (20_000, 40_000):
            choice = v.Selection(limit=limit)
            scores = (0.4, 0.4, 0.3998, 0.3996)
            for step in range(10_000, limit + 1, 10_000):
                self.assertEqual(
                    choice.observe(step, scores[step // 10_000 - 1]), step != 20_000
                )
                self.assertEqual(choice.stop, step == limit)
            self.assertEqual(choice.best_step, 10_000 if limit == 20_000 else 40_000)
            with self.assertRaises(ValueError):
                choice.observe(limit + 10_000, 0.2)
        with self.assertRaises(ValueError):
            v.Selection().observe(10000, float("nan"))

    def test_hard_limit_and_check_interval(self):
        choose = v.Selection()
        with self.assertRaises(ValueError):
            choose.observe(5000, 0.6)
        for i in range(1, 5):
            self.assertTrue(choose.observe(10000 * i, 0.7 - 0.05 * i))
            self.assertEqual(choose.stop, i == 4)
        self.assertEqual(choose.best_step, 40_000)

    def test_five_percent_means_the_actual_second_score_relative_to_the_minimum(self):
        self.assertEqual(v.budget(0.42, 0.4), 20_000)
        self.assertEqual(v.budget(0.42001, 0.4), 40_000)
        self.assertEqual(v.budget(0, 0), 20_000)
        self.assertEqual(v.budget(0.000001, 0), 40_000)
