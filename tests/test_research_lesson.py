"""An independent learner process receives an unmodified policy stream."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from drillbench.studio import cli
from drillbench.studio.laminotomy_two import TASK
from scripts.research import lesson
from tests.test_research_demos import TinyWorld


class ShortLesson(TinyWorld):
    trace = ()

    def __init__(self, case):
        super().__init__()
        self.end = None

    def fingerprint(self):
        return "test"

    def step(self, act):
        obs = super().step(act)
        if self.done:
            self.end = "report"
        return obs


class Lessons(unittest.TestCase):
    def test_no_hidden_or_public_evaluation_in_the_reward_channel(self):
        for name in ("c01.2", "x01.2", "d11.2", "p11.2", "d01.4", "d01", "d00.2"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lesson.select(TASK, name, 10)
        self.assertEqual(
            lesson.select(TASK, "d01.2", 2),
            next(iter(lesson.training(TASK, 2).values())),
        )

    def test_reward_never_depends_on_the_report_alone(self):
        self.assertEqual(lesson.reward(dict(success=False, harm=False)), 0)
        self.assertEqual(lesson.reward(dict(success=True, harm=False)), 1)
        self.assertEqual(lesson.reward(dict(success=False, harm=True)), -1)

    def test_eof_cancels_a_lesson_without_a_receipt_or_a_partial_grade(self):
        read, write = os.pipe()
        report = dict(outcome="handoff", tissue="dura", bleeding="unchecked")
        with os.fdopen(write, "wb") as file:
            file.write(json.dumps(dict(id=0, report=report)).encode() + b"\n")
        out = io.BytesIO()
        with TemporaryDirectory() as folder, os.fdopen(read, "rb") as source:
            path = Path(folder) / "reward.json"
            args = cli.parser().parse_args(["lesson", "p01.2", "--receipt", str(path)])
            with (
                mock.patch("warp.synchronize") as sync,
                self.assertRaises(SystemExit) as stop,
            ):
                lesson.play(args, source.fileno(), out, make=ShortLesson)
            self.assertEqual(stop.exception.code, 20)
            sync.assert_called_once_with()
            self.assertFalse(path.exists())
            self.assertEqual(
                [json.loads(line)["type"] for line in out.getvalue().splitlines()],
                ["hello", "observe", "observe"],
            )

    def test_invalid_command_is_still_an_error(self):
        read, write = os.pipe()
        with os.fdopen(write, "wb") as file:
            file.write(b"{}\n")
        with TemporaryDirectory() as folder, os.fdopen(read, "rb") as source:
            path = Path(folder) / "reward.json"
            args = cli.parser().parse_args(["lesson", "p01.2", "--receipt", str(path)])
            with self.assertRaises(ValueError):
                lesson.play(args, source.fileno(), io.BytesIO(), make=ShortLesson)
            self.assertFalse(path.exists())

    def test_reward_outside_studio_stream_only(self):
        read, write = os.pipe()
        report = dict(outcome="handoff", tissue="dura", bleeding="unchecked")
        with os.fdopen(write, "wb") as file:
            for i in range(3):
                file.write(json.dumps(dict(id=i, report=report)).encode() + b"\n")
        out = io.BytesIO()
        with TemporaryDirectory() as folder, os.fdopen(read, "rb") as source:
            path = Path(folder) / "separate"
            args = cli.parser().parse_args(["lesson", "p01.2", "--receipt", str(path)])
            lesson.play(args, source.fileno(), out, make=ShortLesson)
            self.assertEqual(json.loads(path.read_text()), 1)
        stream = [json.loads(v) for v in out.getvalue().splitlines()]
        self.assertEqual(
            [v["type"] for v in stream],
            ["hello", "observe", "observe", "observe", "terminal", "complete"],
        )
        self.assertEqual(stream[-2]["end"], "report")
        for name in (b"reward", b"hidden", b"success", b"verdict", b"harm"):
            self.assertNotIn(b'"' + name + b'"', out.getvalue())


if __name__ == "__main__":
    # Used only for a CPU cross-environment test of the real Studio stream.
    args = cli.parser().parse_args(sys.argv[1:])
    channel = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        lesson.play(args, sys.stdin.fileno(), channel, make=ShortLesson)
