"""A CPU ligament round, from the published notice to independent replay."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from drillbench.studio import cli, flavectomy as task
from drillbench.studio.evaluation import Evaluation
from scripts.research import flavectomy_exam as exam, flavectomy_study as study
from tests.test_research_flavectomy import COARSE


class Draw(unittest.TestCase):
    def test_cli_reads_the_announced_task_after_new(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as output:
            folder = Path(tmp) / "round"
            cli.main(
                ["exam", "new", str(folder), "--task", task.TASK, "--patients", "2"]
            )
            self.assertIn(task.TASK, output.getvalue())
            self.assertNotIn(
                (folder / "key.txt").read_text().strip(), output.getvalue()
            )
            output.buffer = BytesIO()
            with (
                patch.object(exam.Round, "play") as play,
                patch.object(exam.Round, "compare", return_value=iter([2])) as compare,
                patch.object(cli.sys, "stdin") as source,
            ):
                source.fileno.return_value = 10
                cli.main(["exam", "run", str(folder), "--agent", "test"])
                cli.main(["exam", "compare", str(folder), "--workers", "1"])
                play.assert_called_once_with(
                    "test", fd=10, output=output.buffer, timeout=60.0
                )
                compare.assert_called_once_with(None, 1)
            cli.main(["exam", "open", str(folder)])
            table = folder / "round.flavectomy-exam-1.json"
            self.assertTrue(table.exists())
            with patch.object(
                study, "run", side_effect=AssertionError("should not simulate")
            ):
                cli.main(["exam", "check", str(table)])
            self.assertIn("0 meetings", output.getvalue())

    def test_study_strata_and_new_seeds(self):
        draw = exam.Round.task_for(task.TASK).patients
        with patch.object(study, "spread", wraps=study.spread) as spread:
            a = dict(draw(18, "round A"))
        self.assertEqual(
            [c.args[1:] for c in spread.call_args_list],
            [(study.BAND, 12), (study.HIDDEN, 18)],
        )
        self.assertEqual(a, dict(draw(18, "round A")))
        b = dict(draw(18, "round B"))
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(all(a[x].seed != b[x].seed for x in a))
        self.assertEqual(len({c.seed for c in a.values()}), 18)
        for split in study.SPLITS:
            self.assertFalse(
                {c.seed for c in a.values()}
                & {c.seed for _, c in study.patients(split)}
            )
        for n in (2, 3, 9, 18, 32):
            group = dict(draw(n, "word"))
            self.assertEqual(len(group), n)
            self.assertEqual(sum(c.band is None for c in group.values()), n // 3)
        for case in a.values():
            for thing, limits in ((case, study.HIDDEN), (case.band, study.BAND)):
                if thing:
                    for name, (low, high) in limits.items():
                        self.assertTrue(low <= getattr(thing, name) <= high)
            self.assertEqual(len(case.zero_n), 3)
            self.assertLessEqual(max(map(abs, case.zero_n)), study.ZERO_N)

    def test_public_word_is_required_once_and_changes_the_draw(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "round"
            notice = exam.Round.new(folder, task.TASK, 3, "announced beforehand")
            self.assertFalse({"cases", "key"} & notice.keys())
            self.assertEqual((folder / "key.txt").stat().st_mode & 0o777, 0o600)
            play = exam.Round(folder)
            with self.assertRaisesRegex(ValueError, "waits"):
                _ = play.cases
            play.mix("first")
            with self.assertRaises(ValueError):
                play.mix("second")
            other = exam.Round.drawn(dict(play.notice, word="other"), play.key)
            self.assertTrue(all(play.cases[x].seed != other[x].seed for x in other))
            self.assertEqual(play.cases, exam.Round(folder).cases)
            (folder / "key.txt").write_text("different\n")
            with self.assertRaisesRegex(ValueError, "sealed"):
                exam.Round(folder)


def answer(play, agent, *replies, output=None):
    """Send these replies and close input. A fake camera keeps the pipe tiny."""
    r, w = os.pipe()
    out = output if output is not None else BytesIO()
    with os.fdopen(w, "wb") as sink:
        for i, reply in enumerate(replies):
            sink.write(json.dumps(dict(id=i, **reply)).encode() + b"\n")
    with os.fdopen(r, "rb") as source:
        play.play(agent, fd=source.fileno(), output=out)
    return [json.loads(raw) for raw in out.getvalue().splitlines()]


MOVE = dict(velocity_mm_s=[0.5, 0.0, 0.0], close=False, water_cm=33.0, look=False)
REPORT = dict(report="handoff")


@patch.object(task, "MESH", COARSE)
@patch.object(
    task.Flavectomy, "picture", lambda self, tick=None: np.zeros((12, 12, 3), np.uint8)
)
class Episodes(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())) / "round"
        with patch("secrets.token_hex", return_value="82" * 32):
            exam.Round.new(self.folder, n=2)
        self.play = exam.Round(self.folder)

    def test_attempts_are_spent_only_after_the_first_reply(self):
        for name in ("careful", "../escape", ""):
            with self.assertRaises(ValueError):
                answer(self.play, name)
        for replies in ((), (dict(report="wrong"),)):
            with self.assertRaises(ValueError):
                answer(self.play, "robot", *replies)
            self.assertEqual(self.play.ranking(), [])
        with self.assertRaisesRegex(ValueError, "input closed"):
            answer(self.play, "robot", MOVE)
        self.assertEqual(self.play.remaining("robot"), ["x02.f"])
        (row,) = self.play.ranking()
        self.assertEqual((row["met"], row["lost"], row["rank"]), (1, 1, None))
        messages = answer(self.play, "robot", REPORT)
        self.assertEqual(messages[0]["episodes"], 1)
        self.assertEqual(messages[-1]["type"], "complete")
        with self.assertRaisesRegex(ValueError, "every patient"):
            answer(self.play, "robot", REPORT)
        body = json.loads(self.play.open().read_text())
        self.assertEqual(body["lost"], {"robot": ["x01.f"]})
        self.assertEqual(exam.Round.check(body, self.folder), 2)

    def test_report_costs_a_try_even_if_the_output_pipe_closes(self):
        class Gone(BytesIO):
            def write(self, b):
                if json.loads(b)["type"] == "terminal":
                    raise BrokenPipeError()
                return super().write(b)

        with self.assertRaises(BrokenPipeError):
            answer(self.play, "robot", REPORT, output=Gone())
        self.assertEqual(self.play.remaining("robot"), ["x02.f"])

    def test_open_verify_rejudge_and_replay(self):
        msgs = answer(self.play, "robot", MOVE, REPORT, REPORT)
        self.assertEqual(msgs[0]["task"], task.TASK)
        self.assertFalse(
            any(
                s in json.dumps(msgs)
                for s in (
                    '"hidden"',
                    '"zero_n"',
                    '"seed"',
                    '"verdict"',
                    '"success"',
                    self.play.key,
                )
            )
        )
        path = self.play.open()
        table = json.loads(path.read_text())
        self.assertEqual(exam.Round.check(table), 2)
        self.assertEqual(exam.Round.check(table, self.folder), 2)
        for label, case in self.play.cases.items():
            name = f"{label}-robot"
            record = study.read(self.folder, label, "robot", table["profile"])
            self.assertEqual(record["hidden"], json.loads(json.dumps(asdict(case))))
            self.assertEqual(len(record["seen"]), len(record["trace"]) + 1)
            exam.again(table, self.folder, name)
        kind = self.play.rules.kind
        ev = Evaluation(self.folder, published={})
        self.assertIn(kind, ev.sets())
        self.assertEqual(ev.board(kind)["standings"], table["standings"])
        self.assertEqual(ev.episode("x01.f", "robot")["frames"], 2)
        for field in ("cases", "episodes", "policies", "standings"):
            with self.subTest(field=field):
                wrong = deepcopy(table)
                if field == "cases":
                    wrong[field]["x01.f"]["seed"] += 1
                elif field == "episodes":
                    wrong[field][0]["verdict"] = "completed"
                elif field == "policies":
                    wrong[field]["robot"]["score"] = 1.0
                else:
                    wrong[field][0]["score"] = 1.0
                with self.assertRaises(ValueError):
                    exam.Round.check(wrong)
        # A verdict is not an end reason. Calling the judge with 'handed_over'
        # as an end would otherwise give the same answer without a report.
        swapped = deepcopy(table)
        swapped["episodes"][0].update(end="handed_over", report=None)
        with self.assertRaisesRegex(ValueError, "end reason"):
            exam.Round.check(swapped)
        film = self.folder / "x02.f-robot.film"
        film.write_bytes(film.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "film"):
            exam.Round.check(table, self.folder)
