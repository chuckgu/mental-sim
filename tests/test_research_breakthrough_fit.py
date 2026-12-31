import unittest

import numpy as np


class Thresholds(unittest.TestCase):
    def test_scan_of_each_threshold_matches_separate_alarm_counts_and_delays(self):
        from scripts.research.breakthrough_fit import scan
        from scripts.research.breakthrough_signal import events, available

        s = np.random.default_rng(8).integers(0, 15, 1500).astype(float)
        s[500:800] = 0
        s[854:944] = 15
        s[947:999] = 16
        s[1100:1105] = 20
        levels = np.arange(0.5, 22, 0.5)
        for hole, contact in ((None, None), (1.701, 2.6), (1.71, 1.8), (2.2, None)):
            totals = scan(s, levels, hole, contact)
            for level, row in zip(levels, totals, strict=True):
                ids = events(s, level)
                fp = sum(hole is None or (i + 1) * 0.002 < hole for i in ids)
                good = fast = delay = 0
                if len(ids) and hole is not None and (ids[0] + 1) * 0.002 >= hole:
                    ready = available(ids[0])
                    good = int(contact is None or ready < contact)
                    fast = int(good and ready - hole <= 0.200000001)
                    delay = round((ready - hole) * 1.0e6) if fast else 0
                self.assertEqual(tuple(row), (fast, good, fp, delay))

    def test_time_uses_first_hole_not_first_sample_rounded_down(self):
        from scripts.research.breakthrough_fit import scan

        s = np.zeros(300)
        s[49] = 4
        s[150] = 8
        expected = [
            (0, 0, 1, 0),  # first sample at 100ms but plate let go 125 us later
            (0, 1, 0, 0),  # first at 302, acted at 400
            (0, 0, 0, 0),  # detector silent
        ]
        got = scan(s, np.array([4, 8, 9]), 0.100125, None)
        np.testing.assert_array_equal(got, expected)

    def test_contact_on_command_boundary_is_not_a_prevented_crossing(self):
        from scripts.research.breakthrough_fit import scan

        s = np.zeros(200)
        s[72] = 5.0
        for contact, want in ((0.2, 0), (0.200125, 1)):
            got = scan(s, np.array([5.0]), 0.13, contact)
            self.assertEqual(got[0, 0], want)

    def test_selection_refuses_every_wrong_case_before_loading_data(self):
        from scripts.research.breakthrough_fit import train
        from scripts.research.breakthrough_trace import selected

        trial = selected("develop")
        for group in (
            trial[:-1],
            trial + [trial[0]],
            trial[1:] + [trial[0]],
            trial[:-1] + [selected("evaluate")[0]],
            selected("evaluate"),
        ):
            with self.subTest(n=len(group)), self.assertRaises(ValueError):
                train(None, group)

    def test_early_detection_has_priority_only_within_false_alarm_budget(self):
        from scripts.research.breakthrough_fit import best

        levels = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        table = np.array(
            [
                (150, 150, 16, 500),
                (111, 120, 15, 6),
                (111, 120, 14, 12),
                (111, 120, 14, 11),
                (110, 150, 0, 10),
            ]
        )
        self.assertEqual(best(table, levels, 150), 3)
        self.assertIsNone(best(table[:1], levels[:1], 150))

    def test_without_detectable_openings_an_impressive_silence_is_not_a_detection(self):
        from scripts.research.breakthrough_fit import best

        t = np.array([[0, 0, 20, 0], [0, 0, 0, 0]])
        self.assertIsNone(best(t, np.array([0.1, 0.2]), 150))
