"""Tests of the time-to-report target with the original 10 Hz decision clock."""

import unittest

import numpy as np
import torch

from . import batches, countdown, features as f, validation
from .test_validation import FINISH, OTHER, trace


class AmbiguousWait(unittest.TestCase):
    def test_median_when_the_last_five_frames_look_alike(self):
        # A toy predictor sees the same input on five consecutive frames.
        # The best constant L1 prediction in that group is the median.
        teacher = trace(125, 124, OTHER)
        groups = np.arange(len(teacher)) // 5
        left = np.minimum(10.0, np.arange(124, -1, -1) / 10)
        binary = teacher.copy()
        timed = teacher.copy()
        for group in np.unique(groups):
            where = groups == group
            binary[where, 13:] = np.median(teacher[where, 13:], axis=0)
            remaining = np.median(left[where])
            timed[where, 13:] = countdown.command(np.append(OTHER, remaining))[13:]
        old, new = (validation.trial(teacher, row) for row in [binary, timed])
        self.assertTrue(old["missing"])
        self.assertEqual(new["delta_s"], -0.4)
        self.assertTrue(new["match"])


class TimeTarget(unittest.TestCase):
    def setUp(self):
        # In-memory trace with two outcomes and a boundary inside one ACT chunk.
        self.data = data = object.__new__(batches.Frames)
        data.key = "train"
        data.spans = [(0, 126), (126, 242)]
        data.actions = torch.tensor(
            np.concatenate((trace(126, 125), trace(116, 115, OTHER))),
            dtype=torch.float32,
        )
        data.states = torch.arange(242.0)[:, None]
        data.frames = lambda ids, device: torch.empty((len(ids), 0))

    def test_cap_labels_and_sampling(self):
        base = batches.Prefix(self.data, 2, 5)
        timed = batches.Prefix(self.data, 2, 5, timed=True)
        a, b = (torch.Generator().manual_seed(1729) for _ in range(2))
        self.assertEqual(timed.decisions, base.decisions)
        self.assertEqual(timed.reports.tolist(), [125, 241])
        for _ in range(10):
            self.assertTrue(torch.equal(base.sample(8, a), timed.sample(8, b)))
        self.assertTrue(torch.equal(base.values[f.STATE], timed.values[f.STATE]))
        z = timed.values[f.ACTION]
        self.assertTrue(torch.equal(z[:, :13], base.values[f.ACTION][:, :13]))
        self.assertFalse(z[~timed.labelled, 13:21].any())
        stats = timed.stats[f.ACTION]
        np.testing.assert_array_equal(stats["mean"][13:15], [0.5, 0.5])
        y = (z * stats["std"] + stats["mean"]).numpy()
        self.assertEqual(
            timed[23][countdown.MASK].tolist(), [False, False, True, True, True]
        )
        np.testing.assert_allclose(
            y[[0, 24, 25, 26, 125, 126, 240, 241], -1],
            [10, 10, 10, 9.9, 0, 10, 0.1, 0],
            atol=1e-6,
        )
        for i in (25, 125):
            np.testing.assert_array_equal(y[i, 13:21], FINISH[13:])
        np.testing.assert_array_equal(y[141, 13:21], OTHER[13:])
        self.assertEqual(
            timed[124][countdown.MASK].tolist(), [True, True, False, False, False]
        )
        self.assertEqual(
            timed[124]["action_is_pad"].tolist(), [False, False, True, True, True]
        )
        self.assertEqual(self.data.actions[:, 13:15].sum(), 2)
        self.data.actions[-1, 13:] = 0
        with self.assertRaisesRegex(ValueError, "final report"):
            batches.Prefix(self.data, 2, 5, timed=True)

    def test_strict_threshold_and_content(self):
        x = np.stack([np.append(FINISH, n) for n in (0.501, 0.5, 0.499, -0.1)])
        # No clipping of logits before choosing among labels.
        x[:, 13:15] = [2.0, 3.0]
        decoded = countdown.command(x)
        self.assertFalse(decoded[:2, 13:].any())
        for i in (2, 3):
            np.testing.assert_array_equal(decoded[i], FINISH)
        np.testing.assert_array_equal(countdown.command(FINISH), FINISH)
        x[0, -1] = np.nan
        with self.assertRaises(ValueError):
            countdown.command(x)

    def test_outside_window_only_content_gradient_is_zero(self):
        class Model(torch.nn.Module):
            def forward(self, batch):
                return predicted, latent

        class Policy:
            model = Model()

            def __call__(self, batch):
                self.keys = set(batch)
                y, extra = self.model(batch)
                return (y - batch[f.ACTION]).abs().sum(), extra

        policy = Policy()
        predicted = torch.ones((1, 2, 22), requires_grad=True)
        latent = object()
        batch = {
            countdown.MASK: torch.tensor([[False, True]]),
            f.ACTION: torch.zeros_like(predicted),
        }
        loss, other = countdown.loss(policy, batch)
        self.assertIs(other, latent)
        self.assertEqual(policy.keys, {f.ACTION})
        loss.backward()
        expected = torch.ones_like(predicted)
        expected[0, 0, 13:21] = 0
        self.assertTrue(torch.equal(predicted.grad, expected))
        self.assertIs(policy.model(batch)[0], predicted)
