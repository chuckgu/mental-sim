import unittest

import numpy as np


def path(n=500):
    arm = np.zeros((n, 7))
    d = np.linspace(-5.99, -0.01, n)
    arm[:, 2] = -d - 5.0  # same bone position up to a harmless constant
    return dict(arm=arm, depth_mm=d, peak_mm=np.maximum.accumulate(d))


def truth(**overrides):
    x = dict(
        first_s=0.450125,
        first_depth_mm=-0.15,
        first_dura_s=0.763,
        time_s=1.0,
        outcome="opened",
        deepest_mm=0.77,
        opened_mm2=2.0,
    )
    return {**x, **overrides}


class Detect(unittest.TestCase):
    def test_does_not_dismiss_a_false_alarm_in_the_packet_that_opens_the_plate(self):
        from scripts.research.breakthrough_score import score

        signal = score([224, 300], truth(), path(), 6.0)
        # 450ms is 125us before the substep, the packet is delivered afterwards.
        self.assertEqual(signal["false"][0][0], 224)
        self.assertEqual(signal["post"]["sample"], 300)
        self.assertEqual(signal["post"]["alarm_us"], 151875)
        self.assertEqual(signal["post"]["action_us"], 249875)
        self.assertEqual(signal["post"]["depth_mm"], path()["depth_mm"][300])
        self.assertEqual(signal["post"]["ready_depth_mm"], path()["depth_mm"][349])
        self.assertAlmostEqual(
            signal["post"]["advance_mm"], path()["depth_mm"][300] + 0.15
        )
        self.assertTrue(signal["post"]["before_contact"])

    def test_all_preopening_alerts_are_counted_when_no_hole_was_made(self):
        from scripts.research.breakthrough_score import score

        data = path()
        a = truth(first_s=None, first_depth_mm=None, first_dura_s=None)
        self.assertEqual(score([], a, data, 6.0), dict(false=[], post=None))
        # include a 0.1 s retreat of the bone during one alert
        data["arm"][200, 2] -= 0.2
        ix = [0, 200, 375, 405, 490]
        r = score(ix, a, data, 6.0)
        self.assertEqual(
            [f[1] for f in r["false"]],
            ["outer", "trabecular", "transition", "entry", "inner"],
        )
        self.assertEqual([f[2] for f in r["false"]], [False, True, False, False, False])
        self.assertIsNone(r["post"])

    def test_exact_contact_when_the_action_arrives_is_too_late(self):
        from scripts.research.breakthrough_score import score

        for t, ok in ((0.7, False), (0.700125, True), (None, True)):
            s = score([300], truth(first_dura_s=t), path(), 6.0)
            self.assertEqual(s["post"]["before_contact"], ok)

    def test_summary_does_not_count_stopping_before_a_hole_as_detection(self):
        from scripts.research.breakthrough_score import score, summarize

        a = [
            truth(),
            truth(),
            truth(),
            truth(first_s=None, first_depth_mm=None, first_dura_s=None),
        ]
        records = [
            score(ix, info, path(), 6.0)
            for ix, info in zip(([300], [10, 90, 250], [], [111]), a)
        ]
        result = summarize(records, 3)
        self.assertEqual(result["trials"], 4)
        self.assertEqual(result["false"], 3)
        self.assertEqual(result["false_trials"], 2)
        self.assertEqual(result["false_per_trial"], 0.75)
        self.assertAlmostEqual(result["extra_s"], 3.9)
        self.assertEqual(result["post"], 2)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["first_before_contact"], 1)
        self.assertEqual(result["first_timely"], 0)
        self.assertEqual(result["post_with_earlier_false"], 1)
        self.assertAlmostEqual(result["alarm_ms"], (151.875 + 51.875) / 2)
        self.assertAlmostEqual(result["action_ms"], (249.875 + 149.875) / 2)

    def test_zero_openings_do_not_fabricate_zero_latency(self):
        from scripts.research.breakthrough_score import summarize

        blank = summarize([dict(false=[], post=None)], 0)
        self.assertIsNone(blank["alarm_ms"])
        self.assertIsNone(blank["depth_mm"])
        self.assertEqual(blank["missed"], 0)

    def test_layer_policy_signals_on_the_final_packet_only_if_it_declares(self):
        from scripts.research.breakthrough_score import declaration

        self.assertEqual(
            declaration(truth(first_s=None, first_depth_mm=None), path(), 6.0)["false"][
                0
            ][0],
            499,
        )
        self.assertEqual(
            declaration(truth(outcome="timeout"), path(), 6.0),
            dict(false=[], post=None),
        )
        hit = declaration(truth(), path(), 6.0)
        self.assertEqual(hit["post"]["action_us"], 549875)
        self.assertFalse(hit["post"]["before_contact"])


class Respond(unittest.TestCase):
    def test_lifting_during_a_false_alarm_cannot_earn_early_detection(self):
        from scripts.research.breakthrough_score import response

        branch = dict(
            action_s=0.2,
            sample=92,
            opened_s=0.23,
            pre_peak_mm=-0.04,
            peak_mm=0.17,
            pre_mm2=0.0,
            post_mm2=0.111,
            raised_mm=2.07,
        )
        r = response(truth(), {}, branch)
        self.assertFalse(r["opened"])
        self.assertTrue(r["unsealed_on_lift"])
        self.assertTrue(r["premature"])
        self.assertFalse(r["contact"])
        self.assertFalse(r["before_lift"])
        self.assertAlmostEqual(r["peak_mm"], 0.17)

    def test_not_open_on_alarm_but_open_at_action_is_kept_separate(self):
        from scripts.research.breakthrough_score import response

        b = dict(
            sample=214,
            action_s=0.5,
            opened_s=0.450125,
            pre_peak_mm=0.32,
            peak_mm=0.65,
            pre_mm2=0.2,
            post_mm2=0.2,
            raised_mm=1.9,
        )
        r = response(truth(), {}, b)
        self.assertTrue(r["premature"])
        self.assertTrue(r["opened"])
        self.assertTrue(r["contact"])
        self.assertFalse(r["before_lift"])
        self.assertFalse(r["unsealed_on_lift"])

    def test_no_alarm_runs_existing_declaration_and_its_existing_lift(self):
        from scripts.research.breakthrough_score import response

        ref = {"lift.peak_mm": 0.71, "lift.raised_mm": 1.92}
        first = response(truth(deepest_mm=0.66), ref, None)
        self.assertTrue(first["fallback"])
        self.assertTrue(first["contact"])
        self.assertTrue(first["before_lift"])
        self.assertEqual(first["peak_mm"], 0.71)
        second = response(
            truth(deepest_mm=0.3, first_dura_s=None, outcome="timeout"), {}, None
        )
        self.assertFalse(second["contact"])
        self.assertIsNone(second["raised_mm"])
        self.assertTrue(second["opened"])
        self.assertFalse(second["declared"])

    def test_change_credits_only_saved_contacts_with_an_open_plate(self):
        from scripts.research.breakthrough_score import compare

        def r(contact, opened):
            return dict(contact=contact, opened=opened)

        change = compare(
            [r(True, True), r(True, True), r(False, True), r(False, False)],
            [r(False, True), r(False, False), r(True, True), r(False, False)],
        )
        self.assertEqual(change["averted_open"], 1)
        self.assertEqual(change["averted_aborted"], 1)
        self.assertEqual(change["new_contact"], 1)
        self.assertEqual(change["closed_early"], 1)


class ThinAlerts(unittest.TestCase):
    def test_count_thin_before_and_not_yet_open_without_retuning(self):
        from scripts.research.breakthrough_score import score, summarize

        info = truth(first_s=0.90, thin_s=0.700125)
        result = score([349, 400, 449], info, path(), 6.0)
        self.assertEqual([a[3] for a in result["false"]], [False, True])
        self.assertEqual(result["post"]["sample"], 449)
        summary = summarize([result], 1)
        self.assertEqual(summary["false"], 2)
        self.assertEqual(summary["thin_false"], 1)
        self.assertEqual(summary["other_false"], 1)
        self.assertEqual(summary["extra_s"], 2.6)

    def test_thin_alarm_also_counts_when_the_plate_never_opens(self):
        from scripts.research.breakthrough_score import score, summarize

        r = score([245], truth(first_s=None, thin_s=0.492), path(), 6.0)
        s = summarize([r], 0)
        self.assertEqual(s["thin_false"], 1)
        self.assertEqual(s["other_false"], 0)
        self.assertEqual(s["first_timely"], 0)
