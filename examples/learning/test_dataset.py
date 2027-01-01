"""Run in the standalone learner environment. No CUDA or network required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from . import convert, features as f, records


def observation(i=0):
    arm = np.random.default_rng(i).normal(size=(50, 8))
    return dict(
        time_s=i / 10,
        tip_mm=arm[-1, :3].tolist(),
        arm=arm.tolist(),
        mouth_mm=[1.7538569596393672, -2.433923943989326, 0.8],
        height_cm=50.0 + i / 2,
        irrigation=bool(i % 2),
        valve=True,
        vacuum_mmhg=-80.0,
    )


def motion(i=0):
    return dict(
        arm=dict(
            target_mm=None
            if i == 0
            else [-1.216961971994663, -0.8769284798196836, 2.8499999999999996],
            rpm=80000.0,
            speed_mm_s=5.0,
        ),
        water=dict(
            mouth_mm=[1.5, -2.0, 3.0],
            irrigation=True,
            valve=bool(i % 2),
            vacuum_mmhg=-75.0,
            height_cm=62.75,
        ),
    )


REPORT = dict(report=dict(outcome="handoff", tissue="dura", bleeding="unchecked"))


def sample(root, episodes=2, steps=4):
    names = [f"d{k:02d}.2" for k in range(episodes)]
    spec = dict(
        format=records.FORMAT,
        task=f.TASK,
        key="test",
        policy="test",
        fps=10,
        episodes=names,
        image_shape=[360, 360, 3],
        arm=dict(channels=list(f.CHANNELS), rows=50, step_s=0.002),
    )
    records.prepare(root, spec)
    for k, name in enumerate(names):
        with records.writer(root, name) as add:
            for i in range(steps):
                image = np.random.default_rng(k * steps + i).integers(
                    0, 256, (360, 360, 3), dtype=np.uint8
                )
                add(
                    dict(observation(i), height_cm=50.0 + i / 2 + k),
                    REPORT if i == steps - 1 else motion(i),
                    cv2.imencode(".png", image)[1].tobytes(),
                )
        records.receipt(
            root,
            name,
            steps,
            dict(
                verdict="handed_over",
                success=True,
                harm=False,
                directives={"dura": {"broken": False}},
            ),
        )


class Coding(unittest.TestCase):
    def test_lossless_typed_fields(self):
        obs = observation(2)
        self.assertEqual(f.observation(f.state(obs)), obs)
        self.assertEqual(f.state(obs).shape, (411,))
        for reply in [
            motion(0),
            motion(1),
            REPORT,
            dict(report=dict(outcome="opened", tissue="ligament", bleeding="dry")),
        ]:
            np.testing.assert_array_equal(f.action(reply).shape, (21,))
            self.assertEqual(f.reply(f.action(reply)), reply)

    def test_reject_hidden_or_wrong_fields(self):
        with self.assertRaises(ValueError):
            f.state(dict(observation(), blood_ml=1.0))
        with self.assertRaises(ValueError):
            f.state(dict(observation(), arm=np.zeros((8, 50)).tolist()))
        with self.assertRaises(ValueError):
            f.state(dict(observation(), height_cm=float("nan")))
        with self.assertRaises(ValueError):
            f.action(dict(motion(), success=True))


class Dataset(unittest.TestCase):
    def test_official_round_trip(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        with TemporaryDirectory() as home:
            src, dst = Path(home) / "raw", Path(home) / "official"
            sample(src)
            result = convert.export(src, dst)
            self.assertEqual(result["frames"], 8)
            self.assertEqual(result["episodes"], 2)
            self.assertEqual(result["rgb_max_error"], 0)
            self.assertEqual(result["psnr_db"], "infinite")
            self.assertEqual(result["state_max_error"], 0.0)
            self.assertEqual(result["action_max_error"], 0.0)
            ds = LeRobotDataset(convert.LOCAL, root=dst, video_backend="pyav")
            self.assertEqual(ds.meta.info["codebase_version"], "v3.0")
            self.assertEqual(tuple(ds[0][f.CAMERA].shape), (3, 360, 360))
            self.assertEqual(f.reply(ds[3]["action"].numpy()), REPORT)
            self.assertEqual(float(ds[4]["timestamp"]), 0.0)
            self.assertFalse(
                set(ds.features)
                & {"directives", "success", "verdict", "harm", "hidden"}
            )
            self.assertEqual(ds.meta.total_episodes, 2)
            # Never merge a different raw cohort into a finished directory.
            with self.assertRaises(FileExistsError):
                convert.export(src, dst)

    def test_practice_data_is_a_sibling_never_part_of_the_training_dataset(self):
        import json

        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw"
            dst = Path(tmp) / "learner"
            sample(src, episodes=2, steps=4)
            sample(src / "practice", episodes=1, steps=3)
            note = src / "practice" / "manifest.json"
            body = json.loads(note.read_text())
            with self.assertRaisesRegex(ValueError, "practice"):
                convert.pair(src, dst)
            self.assertFalse(dst.exists())
            note.write_text(json.dumps(dict(body, key=records.PRACTICE)))
            results = convert.pair(src, dst)
            self.assertEqual(results["train"]["frames"], 8)
            self.assertEqual(results["practice"]["frames"], 3)
            self.assertNotIn(dst, convert.practice_path(dst).parents)
            self.assertEqual(convert.pair(src, dst, check=True), results)
            proof = json.loads(
                (convert.practice_path(dst) / "verification.json").read_text()
            )
            self.assertEqual(proof["key"], records.PRACTICE)

    def test_reject_unfinished_episode(self):
        with TemporaryDirectory() as home:
            src, dst = Path(home) / "raw", Path(home) / "official"
            sample(src)
            (src / "outcomes" / "d01.2.json").unlink()
            with self.assertRaisesRegex(ValueError, "Unfinished"):
                convert.export(src, dst)
            self.assertFalse(dst.exists())

    def test_psnr_over_pixels(self):
        image = np.zeros((4, 5, 3), np.uint8)
        quality = convert.Quality()
        quality.add(image, image)
        quality.add(image, np.full_like(image, 255))
        self.assertAlmostEqual(quality.psnr_db, 10 * np.log10(2))
