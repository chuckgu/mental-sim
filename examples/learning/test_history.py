"""A model may use only the public samples that have already arrived."""

import unittest

import numpy as np

from . import features as f, history


def signals(n):
    raw = np.zeros((n, len(f.STATE_NAMES)), dtype=np.float32)
    raw[:, 0] = np.arange(n) / 10
    raw[:, 1:4] = np.arange(n)[:, None] + [0, 1, 2]
    raw[:, 7] = np.arange(n) + 20
    raw[:, 8] = np.arange(n) % 2
    raw[:, 9] = 1 - raw[:, 8]
    arm = raw[:, 11:].reshape(n, 50, 8)
    arm[:, :, 3] = 3 * np.arange(n)[:, None]
    arm[:, :, 4] = 4 * np.arange(n)[:, None]
    arm[:, :25, 3:5] *= -1
    arm[:, -1, 6] = 60000 + np.arange(n)
    return raw


class History(unittest.TestCase):
    def test_complete_intervals_and_mask_do_not_include_the_initial_row(self):
        x = signals(21)
        rows = history.sequence(x)
        self.assertEqual(rows.shape, (21, 150, 9))
        self.assertFalse(rows[:5].any())
        self.assertEqual(rows[5, :, 0].sum(), 1)
        np.testing.assert_array_equal(rows[5, -1], [1, 5, 6, 7, 15, 60005, 1, 0, 25])
        self.assertEqual(rows[10, :, 0].sum(), 3)
        np.testing.assert_array_equal(
            rows[10, 0], [1, 10, 11, 12, 27.5, 60010, 0, 1, 30]
        )
        np.testing.assert_array_equal(rows[10, -2], rows[5, -1])
        self.assertEqual(rows[11, -1, 4], 45.0)
        np.testing.assert_array_equal(rows[19, 0], rows[10, 0])
        self.assertTrue((rows[19, 1:120] == 0).all())
        self.assertEqual(rows[20, 1, 4], 77.5)

    def test_every_stream_prefix_is_identical_to_the_offline_record(self):
        states = signals(1201)
        expected = history.sequence(states)
        online = history.Trail()
        actual = np.stack([online.observe(v) for v in states])
        np.testing.assert_array_equal(expected, actual)
        self.assertTrue((actual[-1, :, 0] == 1).all())
        self.assertEqual(actual[-1, 0, 1], 10)
        self.assertEqual(actual[-1, 119, 1], 1200)
        self.assertEqual(actual[-1, 120, 1], 1055)
        online.reset()
        self.assertFalse(online.observe(states[0]).any())
        with self.assertRaises(ValueError):
            online.observe(states[2])

    def test_no_future_mechanism_or_outcome_channel(self):
        x = signals(201)
        expected = history.sequence(x)
        x[76:, 1:] *= -3
        x[:, 4:7] = 29  # suction tip
        x[:, 10] = -120  # vacuum
        x[:, 11:].reshape(len(x), 50, 8)[:, :, [0, 1, 2, 7]] = 111
        np.testing.assert_array_equal(expected[:76], history.sequence(x)[:76])
        with self.assertRaises(ValueError):
            history.sequence(np.column_stack((x, np.arange(len(x)))))
        # Reusing a patient clock without resetting must also fail.
        with self.assertRaises(ValueError):
            history.sequence(np.concatenate([x, x]))
