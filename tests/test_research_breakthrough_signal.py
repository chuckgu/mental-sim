"""An intervention may use only the robot packets already received."""

import unittest

import numpy as np


def arm_series(n):
    t = np.arange(n) / 500.0
    x = -1.5 * np.cos(t * 4.0)
    return np.column_stack(
        [x, x * 0, 1.0 - t, t + 0.1, np.cos(t), np.sin(t) + 1.0, t * 3 + 1.0]
    )


class Signals(unittest.TestCase):
    def test_map_only_uses_same_cell_of_last_pass_not_the_current_one(self):
        from scripts.research.breakthrough_signal import previous

        x = np.array(
            [-1.5, -0.6, 0.0, 0.01, 1.4, 1.5, 0.01, -0.60, -1.4, -0.60, 0.0, 1.4]
        )
        f = np.array([5, 2, 3, 5, 6, 10, 1, 4, 8, 8, 20, 2])
        # Centre of the path was traversed twice in the first pass,
        # just once (1 N) in the second. Neither third-pass value can
        # affect which reference is used on that third pass.
        got, armed = previous(x, f)
        self.assertFalse(armed[:4].any())
        self.assertTrue(armed[4:].all())
        self.assertEqual(got[6], 4)
        self.assertEqual(got[7], 2)
        self.assertEqual(got[9], 4)
        self.assertEqual(got[10], 1)

    def test_an_unknown_bin_is_not_a_reference_load(self):
        from scripts.research.breakthrough_signal import previous

        before, _ = previous(
            np.array([-1.5, 1.5, 0.0, 0.1]), np.array([2.0, 1.0, 3.0, 4.0])
        )
        self.assertEqual(before[-1], 0.0)

    def test_known_signal_changes_and_direction_of_motion(self):
        from scripts.research.breakthrough_signal import channels

        # Complete a first pass. The power goes up 3 W in 4 ms while
        # the mean axial force falls by 0.2 N.
        a = np.zeros((100, 7))
        a[:, 0] = np.linspace(-1.5, 1.5, 100)
        a[:, 5] = 0.5
        a[:, 6] = 2.0
        a[-2:, 6] = [3.0, 5.0]
        a[-2:, 5] = 0.3
        a[-11:, 2] = -np.arange(11) * 0.002
        s = channels(a, (1.0, 0.0))
        self.assertAlmostEqual(s["rise4"][-1], 3.0)
        self.assertAlmostEqual(s["speed20"][-1], 1.0)
        self.assertAlmostEqual(s["exchange4"][-1], 5.0)
        self.assertAlmostEqual(s["fall2"][-1], -2.0)
        self.assertEqual(s["rise4"][4], 0)

    def test_an_arbitrary_future_cannot_change_any_past_score(self):
        from scripts.research.breakthrough_signal import channels, STRATEGIES

        n = 2790
        full = arm_series(n)
        full[:, 3:] += np.random.default_rng(117).normal(0.0, 0.05, (n, 4))
        ref = channels(full, (1.0, 0.0))
        self.assertEqual(set(ref), {k for group in STRATEGIES.values() for k in group})
        for cutoff in (50, 325, 427, 780, 855, 1550, 2460):
            part = channels(full[:cutoff], (1.0, 0.0))
            for field, values in part.items():
                np.testing.assert_array_equal(
                    values, ref[field][:cutoff], err_msg=field
                )

    def test_cannot_read_a_referee_column_or_nan(self):
        from scripts.research.breakthrough_signal import channels

        arm = arm_series(300)
        with self.assertRaises(ValueError):
            channels(np.column_stack([arm, np.zeros(300)]), (1.0, 0.0))
        arm[-1, 4] = np.nan
        with self.assertRaises(ValueError):
            channels(arm, (1.0, 0.0))

    def test_bone_moving_away_and_toward_have_different_effects(self):
        from scripts.research.breakthrough_signal import corrected

        score = np.array([2.0, 3.0, 4.0])
        motion = np.array([-1.0, 0.5, 0.0])
        np.testing.assert_array_equal(corrected(score, motion), [1.0, 3.0, 4.0])
        np.testing.assert_array_equal(corrected(score, None), [2.0, 3.0, 4.0])

    def test_rearm_needs_fifty_complete_quiet_samples(self):
        from scripts.research.breakthrough_signal import events

        scores = np.zeros(211)
        scores[[2, 52, 103, 104, 105, 154, 205]] = 1.0
        # At 52 only 49 measurements have passed below threshold.
        np.testing.assert_array_equal(events(scores, 1.0), [2, 103, 205])
        self.assertEqual(len(events(scores, 1.1)), 0)

    def test_new_command_clock_cannot_look_ahead(self):
        from scripts.research.breakthrough_signal import available

        self.assertAlmostEqual(available(0), 0.1)
        self.assertAlmostEqual(available(49), 0.1)
        self.assertAlmostEqual(available(50), 0.2)
