"""The two ACT branches must see the same cases and decisions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import batches as b, features as f, history, records
from .convert import export
from .test_dataset import sample


class Batches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        sample(cls.root / "raw", episodes=3, steps=12)
        export(cls.root / "raw", cls.root / "dataset")
        cls.data = b.Frames(cls.root / "dataset", cache=cls.root / "images.npy")

    def test_no_teacher_in_prefix_and_padded_chunk_never_crosses_episode(self):
        data = b.Prefix(self.data, 2, 4, past=True)
        self.assertEqual(tuple(data[0][f.STATE].shape), (411 + history.WIDTH,))
        self.assertFalse(data[0][f.STATE][411:].any())
        self.assertFalse(data[12][f.STATE][411:].any())
        self.assertTrue(
            torch.equal(data[11]["action_is_pad"], torch.tensor([0, 1, 1, 1]).bool())
        )
        snapshots = history.sequence(self.data.states[:12].numpy())
        mask = data[11][f.STATE][411:].view(150, 9)[:, 0]
        np.testing.assert_array_equal(mask.numpy(), snapshots[-1, :, 0])
        self.assertEqual(len(data), 24)
        self.assertEqual(data.decisions["report"], 2)

    def test_current_and_history_prefixes_get_the_same_batches(self):
        current = b.Prefix(self.data, 2, 4)
        remembered = b.Prefix(self.data, 2, 4, past=True)
        a, both = (torch.Generator().manual_seed(57) for _ in range(2))
        for _ in range(9):
            ids = current.sample(8, a)
            self.assertTrue(torch.equal(ids, remembered.sample(8, both)))
            self.assertTrue((ids < 24).all())
            self.assertEqual(int((ids % 12 == 11).sum()), 1)
        x = current.batch(ids, "cpu")
        y = remembered.batch(ids, "cpu")
        self.assertTrue(torch.equal(x[f.STATE], y[f.STATE][:, :411]))
        for key in (f.CAMERA, f.ACTION, "action_is_pad"):
            self.assertTrue(torch.equal(x[key], y[key]))
        self.assertTrue(torch.equal(x[f.CAMERA][0], current[int(ids[0])][f.CAMERA]))

    def test_live_normalization_matches_training_with_no_future_or_prior_patient(self):
        cohort = b.Prefix(self.data, 2, 4, past=True)
        obs = b.LiveState(cohort.stats)
        for start in (0, 12):
            obs.reset()
            for i in range(start, start + 12):
                got = obs(self.data.states[i].numpy())
                self.assertTrue(torch.equal(got, cohort.values[f.STATE][i]))
        empty = cohort.values[f.STATE][0, 411:]
        self.assertFalse(empty.any())
        held = b.for_inference(self.data, cohort.stats)
        self.assertTrue(torch.equal(held[:24], cohort.values[f.STATE]))

    def test_practice_is_never_opened_for_optimization(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            (dest / "verification.json").write_text(
                json.dumps(dict(key=records.PRACTICE))
            )
            with self.assertRaisesRegex(ValueError, "practice"):
                b.Prefix(dest, 2, 4)
