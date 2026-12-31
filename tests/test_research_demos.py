"""CPU checks for public training draws and what crosses the teaching boundary."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from drillbench.studio import cli
from drillbench.studio.laminotomy import Command, Observation, Report
from drillbench.studio.laminotomy_two import TASK
from drillbench.studio.laminotomy_stream import answer, signals
from drillbench.studio.live import Motion
from drillbench.studio.occult import Control
from examples.learning import records
from scripts.research import demos, laminotomy_exam as exam


class Draw(unittest.TestCase):
    def test_same_sampler_distinct_patients_and_no_privileged_policy(self):
        spec = cli.parser().parse_args(
            [
                "demos",
                "demo",
                "--task",
                TASK,
                "--policy",
                "careful",
                "--patients",
                "100",
                "--workers",
                "4",
            ]
        )
        self.assertEqual(
            (spec.patients, spec.workers, spec.policy), (100, 4, "careful")
        )
        cases = demos.training(TASK, 100)
        self.assertEqual(
            list(cases.values()),
            [p for _, p in exam.patients(TASK, 100, "drillbench-train/1")],
        )
        self.assertEqual(len(set(map(demos.identity, cases.values()))), 100)
        self.assertTrue(all(key.startswith("d") for key in cases))
        for key in ("test-round-one", "test-round-two"):
            ranking = dict(exam.patients(TASK, 18, key))
            self.assertFalse(
                set(map(demos.identity, ranking.values()))
                & set(map(demos.identity, cases.values()))
            )
        with self.assertRaises(ValueError):
            demos.teacher(TASK, "oracle")

    def test_overlap_check_includes_opened_round_and_ignores_noise_and_phase(self):
        patient = next(iter(demos.training(TASK, 4).values()))
        same = replace(patient, seed=123, offset_ms=(patient.offset_ms + 1) % 10)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "round-8.json"
            path.write_text(json.dumps(dict(task=TASK, cases={"x01.2": asdict(same)})))
            with self.assertRaisesRegex(ValueError, "overlap"):
                demos.training(TASK, 4, published=Path(folder))
        for name in ("practice", "cases"):
            with patch.object(
                demos.outside if name == "practice" else demos.study,
                name,
                return_value=[("test", same)],
            ):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    demos.training(TASK, 4)

    def test_practice_draw_stays_in_a_separate_archive(self):
        from drillbench.studio.cli import parser

        args = parser().parse_args(
            ["demos", "dest", "--patients", "100", "--with-practice"]
        )
        self.assertTrue(args.with_practice)
        parts = demos.partitions(args.folder, TASK, args.patients, args.with_practice)
        (where, key, train), (where_val, key_val, val) = parts
        self.assertEqual(
            (where, key, train), (Path("dest"), demos.KEY, demos.training(TASK, 100))
        )
        self.assertEqual(where_val, Path("dest/practice"))
        self.assertNotEqual(key_val, demos.KEY)
        self.assertEqual(val, dict(demos.outside.practice(TASK)))
        self.assertEqual(len(val), 10)
        self.assertFalse(
            set(map(demos.identity, train.values()))
            & set(map(demos.identity, val.values()))
        )
        self.assertEqual(demos.partitions(where, TASK, 100, False), parts[:1])

    def test_degenerate_draw_and_invalid_workers(self):
        for n in (0, -1):
            with self.assertRaises(ValueError):
                demos.training(TASK, n)
        with self.assertRaisesRegex(ValueError, "workers"):
            demos.generate(None, TASK, "careful", 4, 0)


class TinyWorld:
    """Like the wire, includes a report decision with its own distinct picture."""

    def __init__(self):
        self.cursor = 0
        self.done = False
        self.sent = []
        self.obs = []
        for i in range(3):
            rgb = np.zeros((360, 360, 3), np.uint8)
            rgb[..., i] = 243
            arm = np.random.default_rng(i).normal(size=(50, 8))
            self.obs.append(
                Observation(
                    i / 10,
                    (1.0, 0.0, 2.32),
                    arm,
                    (-2.0, 1.0, 3.0),
                    55.0,
                    True,
                    i > 0,
                    -40.0,
                    lambda t, a=rgb: a,
                )
            )

    def observe(self):
        return self.obs[self.cursor]

    def step(self, act):
        self.sent.append(act)
        self.cursor += 1
        self.done = self.cursor == 3
        return self.obs[min(2, self.cursor)]

    def result(self):
        return dict(
            verdict="handed_over",
            success=True,
            harm=False,
            end="report",
            time_s=0.2,
            directives={"dura": dict(applied=True, value=0, broken=False)},
            hidden="never forward this",
            blood_ml=0.123,
        )


def act(o):
    if o.time_s == 0:
        return Command(note="private comment")
    if o.time_s < 0.2:
        return Command(
            Motion((1.234, 0.0, 2.0), 2.0, 80000.0),
            Control(True, -40.0, (-2.0, 1.0, 4.0), 60.0, irrigation=False),
        )
    return Report("handoff", "dura")


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = "d001.2"
        self.manifest = demos.manifest(TASK, "careful", [self.index], {"code": "test"})
        records.prepare(self.root, self.manifest)
        self.env = TinyWorld()

    def write(self):
        return demos.record(self.root, self.index, self.env, act)

    def test_matches_the_wire_for_every_decision_and_report(self):
        result = self.write()
        self.assertEqual(result["decisions"], 3)
        self.assertTrue(result["success"])
        self.assertFalse(result["directives"]["dura"]["broken"])
        self.assertNotIn("hidden", result)
        data = list(records.decisions(self.root, self.index))
        self.assertEqual(len(data), 3)
        for i, (obs, action, png) in enumerate(data):
            picture = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)[
                :, :, ::-1
            ]
            expected = self.env.obs[i]
            np.testing.assert_array_equal(picture, expected.image)
            self.assertEqual(obs, json.loads(json.dumps(signals(expected))))
            cmd = answer(json.dumps(dict(id=i, **action)).encode(), i, TASK)
            original = self.env.sent[i]
            if isinstance(cmd, Command):
                self.assertEqual(cmd, replace(original, note=""))
            else:
                self.assertEqual(cmd, original)
        self.assertIsNone(data[0][1]["arm"]["target_mm"])
        self.assertEqual(data[-1][1], {"report": asdict(Report("handoff", "dura"))})
        with ZipFile(self.root / "episodes" / f"{self.index}.zip") as z:
            raw = z.read("frames.jsonl")
            for forbidden in (
                b"private",
                b"hidden",
                b"directives",
                b"success",
                b"verdict",
                b"blood_ml",
            ):
                self.assertNotIn(forbidden, raw)

    def test_first_teacher_commands_survive_the_public_parser(self):
        teacher = demos.teacher(TASK, "careful")
        demos.record(self.root, self.index, self.env, teacher)
        for i, (_, reply, _) in enumerate(records.decisions(self.root, self.index)):
            parsed = answer(json.dumps(dict(id=i, **reply)).encode(), i, TASK)
            self.assertEqual(parsed, replace(self.env.sent[i], note=""))

    def test_resume_and_reject_changed_data(self):
        self.assertIsNone(records.finished(self.root, self.index))
        self.write()
        self.assertTrue(records.finished(self.root, self.index))
        records.prepare(self.root, self.manifest)
        with self.assertRaisesRegex(ValueError, "different"):
            records.prepare(self.root, dict(self.manifest, policy="force"))
        path = self.root / "episodes" / f"{self.index}.zip"
        with path.open("ab") as f:
            f.write(b"oops")
        with self.assertRaisesRegex(ValueError, "changed"):
            records.finished(self.root, self.index)

    def test_interruption_does_not_leave_a_finished_episode(self):
        def broken(o):
            if o.time_s:
                raise ValueError("interruption")
            return act(o)

        with self.assertRaisesRegex(ValueError, "interruption"):
            demos.record(self.root, self.index, self.env, broken)
        self.assertIsNone(records.finished(self.root, self.index))
        self.assertEqual(list((self.root / "episodes").iterdir()), [])
        self.assertFalse(list((self.root / "outcomes").iterdir()))
