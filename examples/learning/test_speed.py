"""The six-run estimate must include both state widths and repeated validation."""

import unittest

import numpy as np
import torch

from . import act, batches, features as f, history, speed


class Timing(unittest.TestCase):
    def test_hours_include_the_pilot_once_and_all_ten_practice_checks(self):
        current = dict(history=False, update_s=0.03, check_per_case_s=0.5)
        past = dict(history=True, update_s=0.04, check_per_case_s=0.6)
        both = speed.estimate([current, past])
        a, b = (10000 * 0.03 + 10 * 0.5) / 3600, (10000 * 0.04 + 10 * 0.6) / 3600
        self.assertAlmostEqual(both["pilot_h"], 4 * b)
        self.assertAlmostEqual(both["six_models_h"], 4 * b + 3 * 2 * a + 2 * 2 * b)
        self.assertAlmostEqual(both["four_models_h"], 8 * (a + b))
        self.assertFalse(both["over_six_hours"])
        slower = speed.estimate([current, dict(past, update_s=0.25)])
        self.assertTrue(slower["over_six_hours"])
        with self.assertRaises(ValueError):
            speed.estimate([current, current])

    def test_generated_batch_has_the_real_shapes_but_no_patient_data(self):
        rows = speed.Example(20)
        for past in (False, True):
            data = batches.Prefix(rows, 1, 100, past=past)
            ids = data.sample(act.BATCH, torch.Generator().manual_seed(act.SEED))
            pack = data.batch(ids, "cpu")
            self.assertEqual(pack[f.STATE].shape, (8, 411 + past * history.WIDTH))
            self.assertEqual(pack[f.CAMERA].shape, (8, 3, 360, 360))
            self.assertEqual(pack[f.ACTION].shape, (8, 100, 21))
            self.assertTrue(all(t.isfinite().all() for t in pack.values()))
            self.assertTrue(np.all(rows.actions.numpy()[:-1, 13:] == 0))
            self.assertEqual(int((ids == 19).sum()), 1)
