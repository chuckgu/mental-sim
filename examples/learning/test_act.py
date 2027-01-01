"""CPU integration checks for ACT. Only generated test frames, no network access."""

from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import act, batches, history, records, validation
from . import features as f
from .convert import export
from .test_dataset import sample, observation


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.dataset = cls.root / "v3"
        sample(cls.root / "raw", episodes=3, steps=5)
        export(cls.root / "raw", cls.dataset)

    def test_no_actions_or_statistics_from_outside_the_prefix(self):
        data = act.Prefix(self.dataset, 2, chunk=4)
        self.assertEqual(len(data), 10)
        self.assertEqual(int(data[4]["action_is_pad"].sum()), 3)
        self.assertEqual(int(data[5]["action_is_pad"].sum()), 0)
        self.assertEqual(int(data[-1]["action_is_pad"].sum()), 3)
        self.assertEqual(data[0][f.CAMERA].shape, (3, 360, 360))
        self.assertEqual(data[0][f.STATE].shape, (411,))
        self.assertEqual(data[0][f.ACTION].shape, (4, 21))
        raw = np.stack(
            [
                f.state(dict(observation(i), height_cm=50.0 + i / 2 + k))
                for k in range(2)
                for i in range(5)
            ]
        )
        np.testing.assert_allclose(
            data.stats[f.STATE]["mean"], raw.mean(axis=0), rtol=1e-6, atol=1e-7
        )
        with self.assertRaises(ValueError):
            act.Prefix(self.dataset, 4, chunk=4)

    def test_history_selection_and_reload_use_past_observations_only(self):
        train = self.root / "long"
        sample(self.root / "long-raw", episodes=2, steps=11)
        export(self.root / "long-raw", train)
        # Disjoint lengths. The held observations cannot affect input statistics.
        practice = batches.Frames(self.dataset)
        practice.key = records.PRACTICE
        path = self.root / "past"
        with (
            patch.object(validation, "INTERVAL", 1),
            patch.object(validation, "MAX_UPDATES", 1),
        ):
            info = act.fit(
                train,
                path,
                2,
                steps=1,
                batch_size=2,
                device="cpu",
                pretrained=False,
                past=True,
                practice=practice,
            )
        self.assertTrue(info["history"])
        self.assertEqual(info["best_step"], 1)
        self.assertEqual(info["checks"][0]["patients"], 3)
        actor = act.TeacherClone(path, "cpu")
        self.assertEqual(
            actor.policy.config.input_features[f.STATE].shape, (411 + history.WIDTH,)
        )
        self.assertEqual(actor.stats[f.STATE]["mean"][0].item(), 0.5)
        self.assertEqual(actor.state.trail.count, 0)
        x = actor.state(f.state(observation()))
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(actor.state.trail.count, 1)
        actor.reset()
        self.assertEqual(actor.state.trail.count, 0)

    def test_offline_countdown_uses_the_same_model_on_reload(self):
        path = self.root / "timed"
        training = batches.Frames(self.dataset)
        practice = batches.Frames(self.dataset)
        practice.key = records.PRACTICE
        with (
            patch.object(validation, "INTERVAL", 1),
            patch.object(validation, "MAX_UPDATES", 1),
        ):
            info = act.fit(
                training,
                path,
                2,
                steps=1,
                batch_size=2,
                device="cpu",
                pretrained=False,
                past=True,
                practice=practice,
                timed=True,
            )
        self.assertEqual(info["report_seconds"], dict(cap=10, below=0.5))
        self.assertEqual(info["checks"][0]["patients"], 3)
        actor = act.TeacherClone(path)
        self.assertEqual(actor.stats[f.ACTION]["mean"].numel(), 22)
        decoded = act.validate(
            actor.policy,
            practice,
            batches.for_inference(practice, actor.stats),
            actor.stats[f.ACTION],
            "cpu",
            2,
        )
        self.assertEqual(
            decoded, {k: v for k, v in info["checks"][0].items() if k != "step"}
        )

    def test_real_weights_change_after_early_prefix_is_saved(self):
        train = self.root / "pilot-training"
        sample(self.root / "pilot-raw", episodes=2, steps=9)
        export(self.root / "pilot-raw", train)
        practice = batches.Frames(self.dataset)
        practice.key = records.PRACTICE
        path = self.root / "pilot"
        # At step 2 the best weights are from step 1. A later win must
        # replace the full model and leave the prefix unchanged.
        checks = [
            dict(score=s, patients=3, timely=3, matched=3, motion_error=2 * s)
            for s in (0.20, 0.21, 0.19, 0.22)
        ]
        with (
            patch.object(validation, "INTERVAL", 1),
            patch.object(validation, "SHORT_UPDATES", 2),
            patch.object(validation, "MAX_UPDATES", 4),
            patch.object(act, "validate", side_effect=checks),
        ):
            info = act.fit(
                train,
                path,
                2,
                steps=4,
                batch_size=2,
                device="cpu",
                pretrained=False,
                past=True,
                practice=practice,
                keep_short=True,
            )
        short = path / "short"
        prefix = json.loads((short / "training.json").read_text())
        self.assertEqual((info["best_step"], prefix["best_step"]), (3, 1))
        self.assertEqual(prefix["checks"], info["checks"][:2])
        self.assertEqual(prefix["steps"], 2)
        self.assertEqual(
            (path / "normalization.json").read_bytes(),
            (short / "normalization.json").read_bytes(),
        )
        self.assertNotEqual(
            records.hash_file(path / "model.safetensors"),
            records.hash_file(short / "model.safetensors"),
        )
        self.assertFalse(act.TeacherClone(short, "cpu").policy.training)
        self.assertFalse(act.TeacherClone(path, "cpu").policy.training)

    def test_offline_act_one_step_and_reload(self):
        target = self.root / "model"
        result = act.fit(
            self.dataset,
            target,
            episodes=2,
            steps=1,
            batch_size=2,
            device="cpu",
            pretrained=False,
        )
        self.assertTrue(np.isfinite(result["last_loss"]))
        self.assertEqual(result["frames"], 10)
        self.assertEqual(result["n_obs_steps"], 1)
        self.assertEqual(result["decisions"]["report"], 2)
        self.assertEqual(result["decisions"]["handoff"], 2)
        self.assertEqual(result["decisions"]["both_closed"], 0)
        self.assertEqual(result["decisions"]["mouth_below_surface"], 0)
        self.assertEqual(result["decisions"]["dura"], 2)
        actor = act.TeacherClone(target, "cpu")
        self.assertFalse(actor.policy.training)
        self.assertFalse(actor.policy.config.push_to_hub)
        self.assertEqual(actor.policy.config.n_obs_steps, 1)
        self.assertEqual(actor.policy.config.chunk_size, 100)
        self.assertEqual(actor.policy.config.n_action_steps, 1)
        img = cv2.imencode(".png", np.zeros((360, 360, 3), np.uint8))[1]
        obs = dict(observation(), rgb_png=base64.b64encode(img).decode())
        a = actor(obs)
        actor.reset()
        self.assertEqual(a, actor(obs))
        self.assertTrue(np.all(np.isfinite(f.action(a))))
        self.assertNotIn("verdict", json.dumps(a))
        with self.assertRaises(FileExistsError):
            act.fit(
                self.dataset,
                target,
                episodes=2,
                steps=1,
                batch_size=2,
                device="cpu",
                pretrained=False,
            )
