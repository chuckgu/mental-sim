"""Protocol tests use fresh child processes and no simulator or GPU."""

import base64
import json
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import cv2
import numpy as np

from . import features as f
from .env import LaminotomyEnv, bounded
from .test_dataset import REPORT, motion, observation


def peer(result):
    """A two-decision line peer, including the real stream's image-less terminal."""
    if result in ("drain", "stuck"):
        log = Path(sys.argv[2])

        def terminate(sig, frame):
            log.write_text(log.read_text() + "term\n")
            raise SystemExit(22)

        signal.signal(signal.SIGTERM, terminate)
    demo = "lesson" in sys.argv
    episodes = 1 if demo else 2

    def say(kind, **fields):
        print(json.dumps(dict(type=kind, **fields)), flush=True)

    say(
        "hello",
        task=f.TASK,
        format="drillbench.laminotomy-stream/1",
        episodes=episodes,
        arm=dict(channels=f.CHANNELS, rows=50, step_s=0.002),
        hz=10,
    )
    encoded = cv2.imencode(".png", np.full((360, 360, 3), (2, 3, 4), np.uint8))[1]
    png = base64.b64encode(encoded).decode()
    seq = 0
    for episode in range(episodes):
        for i in range(2):
            say(
                "observe",
                episode=episode,
                id=seq,
                obs=dict(observation(i), rgb_png=png),
            )
            line = sys.stdin.readline()
            if not line:
                if result in ("drain", "stuck"):
                    log.write_text("eof\n")
                    if result == "stuck":
                        signal.pause()
                    # A frame already in flight can exceed the pipe buffer.
                    sys.stdout.buffer.write(b"x" * (2 * 1024 * 1024))
                    sys.stdout.flush()
                    raise SystemExit(20)
                return
            r = json.loads(line)
            assert r.pop("id") == seq
            assert r == (motion(1) if not i else REPORT), r
            seq += 1
        say(
            "terminal",
            episode=episode,
            obs=observation(2),
            end="timeout" if result == "0" else "report",
        )
        if demo:
            Path(sys.argv[sys.argv.index("--receipt") + 1]).write_text(result)
    say("complete", requests=seq, episodes=episodes)


def process(grade):
    return [sys.executable, "-m", "examples.learning.test_env", str(grade)]


class Environment(unittest.TestCase):
    def run_once(self, env, value, options=None, *, timeout=False):
        obs, info = env.reset(options=options)
        self.assertEqual(info, {})
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_array_equal(obs[f.CAMERA][0, 0], [4, 3, 2])
        self.assertEqual(f.observation(obs[f.STATE]), observation(0))
        action = f.action(motion(1))
        self.assertTrue(env.action_space.contains(action))
        obs, reward, terminated, truncated, info = env.step(action)
        self.assertEqual((reward, terminated, truncated, info), (0.0, False, False, {}))
        self.assertEqual(f.observation(obs[f.STATE]), observation(1))
        obs, reward, terminated, truncated, info = env.step(f.action(REPORT))
        self.assertEqual((reward, terminated, truncated), (value, not timeout, timeout))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(info, {"end": "timeout" if timeout else "report"})
        self.assertFalse(obs[f.CAMERA].any())
        self.assertEqual(f.observation(obs[f.STATE]), observation(2))

    def test_terminal_rewards_and_no_dense_feedback(self):
        for value, split in ((1, "practice"), (-1, "train"), (0, "practice")):
            with (
                self.subTest(value=value),
                LaminotomyEnv(split, studio=process(value)) as env,
            ):
                self.run_once(env, value, {"index": 0}, timeout=value == 0)
                with self.assertRaises(RuntimeError):
                    env.step(f.action(REPORT))

    def test_evaluation_and_rank_never_read_scores_or_repeat(self):
        for split in ("evaluation", "exam"):
            opt = (
                dict(folder="unused", agent="lab", studio=process(1))
                if split == "evaluation"
                else dict(exam_command=process(1))
            )
            with self.subTest(split=split), LaminotomyEnv(split, **opt) as env:
                with self.assertRaises(ValueError):
                    env.reset(options={"index": 0})
                self.run_once(env, 0.0)
                self.run_once(env, 0.0)
                with self.assertRaises(RuntimeError):
                    env.reset()

    def test_no_silent_abandonment_or_case_selection_in_an_exam(self):
        with LaminotomyEnv("exam", exam_command=process(1)) as env:
            env.reset()
            with self.assertRaises(RuntimeError):
                env.reset()
            with self.assertRaises(ValueError):
                env.step(np.full(21, np.nan))

    def test_close_drains_after_eof_without_a_signal(self):
        with TemporaryDirectory() as folder:
            events = Path(folder) / "events"
            with LaminotomyEnv("train", studio=process("drain") + [str(events)]) as env:
                env.reset()
                child = env.proc
                with self.assertNoLogs("examples.learning.env", "WARNING"):
                    env.close()
                self.assertEqual(child.returncode, 20)
                self.assertEqual(events.read_text(), "eof\n")
                self.assertTrue(child.stdout.closed)

    def test_only_signal_after_a_shutdown_timeout(self):
        with TemporaryDirectory() as folder:
            events = Path(folder) / "events"
            with LaminotomyEnv(
                "practice", studio=process("stuck") + [str(events)]
            ) as env:
                env.reset()
                child = env.proc
                with (
                    mock.patch("examples.learning.env.CLOSE_TIMEOUT_S", 0.25),
                    self.assertLogs("examples.learning.env", "WARNING") as log,
                ):
                    env.close()
                self.assertEqual(child.returncode, 22)
                self.assertEqual(events.read_text(), "eof\nterm\n")
                self.assertEqual(len(log.output), 1)
                self.assertIn("MPS", log.output[0])

    def test_withdrawal_target_is_not_clipped_to_the_suction_workspace(self):
        # The reference policy lifts the burr to z=9 before moving aside.
        withdraw = motion(1)
        withdraw["arm"].update(target_mm=[1.5, 0.0, 9.0], speed_mm_s=6.5, rpm=0.0)
        with LaminotomyEnv("practice", studio=process(1)) as env:
            values = f.action(withdraw)
            self.assertTrue(env.action_space.contains(values))
            self.assertEqual(f.reply(bounded(values)), withdraw)
            values[4] = values[6] = 12.0
            self.assertEqual(bounded(values)[4], 7.0)
            self.assertEqual(bounded(values)[6], 7.0)

    def test_input_guards(self):
        with self.assertRaises(ValueError):
            LaminotomyEnv("exam")
        with self.assertRaises(ValueError):
            LaminotomyEnv("evaluation")
        with LaminotomyEnv("practice", studio=process(1)) as env:
            with self.assertRaises(ValueError):
                env.reset(options={"index": 10})


if __name__ == "__main__":
    peer(sys.argv[1])
