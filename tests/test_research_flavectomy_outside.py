"""An outside policy on the ligament meets the same episodes as one inside."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from drillbench.studio.flavectomy import PLAN, Case, Command, Flavectomy, Report
from drillbench.studio.flavectomy_stream import FORMAT, answer, session
from drillbench.studio.flavum_view import camera
from drillbench.studio.rongeur import Band
from scripts.research import flavectomy_outside as outside
from scripts.research import flavectomy_policy as policy
from scripts.research import flavectomy_report as report
from scripts.research import flavectomy_study as study
from tests.test_research_flavectomy import Quick, go

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/research"))
import flavectomy as client  # noqa: E402

GOOD = dict(id=4, velocity_mm_s=[1.0, 0, -2.5], close=False, water_cm=33.0)
BLACK = np.zeros((360, 360, 3), np.uint8)


def line(value):
    return json.dumps(value).encode()


def spoken(reply):
    """What a policy inside the program would have to send."""
    if isinstance(reply, Report):
        return dict(report=reply.outcome)
    return dict(asdict(reply), look=False)


def heard(obs):
    """An observation as the reference policies expect it."""
    return SimpleNamespace(
        **{k: obs[k] for k in ("time_s", "jaws", "water_cm")},
        tip_mm=tuple(obs["tip_mm"]),
        force=np.array(obs["force"]),
    )


def converse(cases, start, session=session):
    """A session with a policy in a thread. Returns messages and stored episodes."""
    ask, say = os.pipe(), os.pipe()
    told, kept, wrong = [], [], []

    def simulate():
        with os.fdopen(say[1], "wb") as out:
            try:
                keep = lambda *stored: kept.append(stored)
                session(cases, keep, fd=ask[0], output=out, timeout=20.0)
            except ValueError as fault:
                wrong.append(str(fault))

    thread = Thread(target=simulate)
    thread.start()
    with os.fdopen(say[0], "rb") as source, os.fdopen(ask[1], "wb") as answers:
        for raw in source:
            m = json.loads(raw)
            told.append(m)
            if m["type"] == "observe":
                if m["obs"]["time_s"] == 0.0:
                    act = start(told[0])
                answers.write(line(dict(act(m["obs"]), id=m["id"])) + b"\n")
                answers.flush()
    thread.join()
    os.close(ask[0])
    return told, kept, wrong


class Replies(unittest.TestCase):
    def test_a_command_and_a_report(self):
        command, look = answer(line(dict(GOOD, note="in")), 4)
        self.assertEqual(command, Command((1.0, 0, -2.5), False, 33.0, "in"))
        self.assertTrue(look)
        self.assertFalse(answer(line(dict(GOOD, look=False)), 4)[1])
        said = answer(line(dict(id=4, report="handoff")), 4)[0]
        self.assertEqual(said, Report("handoff"))

    def test_everything_else_is_refused(self):
        bad = [
            dict(GOOD, id=5),
            dict(GOOD, id=True),
            dict(GOOD, extra=1),
            dict(GOOD, note="x" * 81),
            dict(GOOD, look=1),
            dict(GOOD, water_cm="33"),
            dict(GOOD, water_cm=float("nan")),
            dict(GOOD, velocity_mm_s=[0, 0, "1"]),
            dict(GOOD, velocity_mm_s=3),
            dict(id=4, close=False, water_cm=33.0),
            dict(id=4, report="fine"),
            dict(GOOD, report="removed"),
            [4],
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "id 4"):
                answer(line(value), 4)
        for raw in (b"", b"\xfe", b'{"id":4,"id":4}'):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "id 4"):
                answer(raw, 4)


class Eye(Quick):
    def test_the_robot_can_tell_where_a_pixel_looks(self):
        """Every drawn point lies where the published camera puts it."""
        case = Case(band=None, seed=3, side_mm=0.7, height_mm=-0.3)
        env = go(Flavectomy(case), -6.5, policy.LOW_MM, 0.0)
        env.observe().image
        eye, view, c = camera(), env.view, case
        inside = view.kinds >= 0
        point = view.places[inside] + [c.side_mm, c.height_mm - env.sac.shape.roof, 0]
        q = (point - eye["origin_mm"]) @ np.transpose(eye["axes"])
        half, focal = eye["size_px"] / 2, eye["focal_px"]
        row, column = np.nonzero(inside)
        found = half + focal * q[:, 0] / q[:, 2], half - focal * q[:, 1] / q[:, 2]
        np.testing.assert_allclose(found[0], column + 0.5, atol=0.01)
        np.testing.assert_allclose(found[1], row + 0.5, atol=0.01)


@mock.patch.object(Flavectomy, "picture", lambda self, tick=None: BLACK)
class Pipe(Quick):
    CASE = Case(band=Band(at_mm=-3.0, strong=3.0), seed=4, side_mm=0.3, height_mm=-0.2)

    def test_the_record_is_the_same_as_inside(self):
        group = {"plan": policy.policies()["plan"]}

        def start(hello):
            self.assertEqual(hello["format"], FORMAT)
            self.assertEqual(hello["plan"]["water_cm"], PLAN.water_cm)
            act = group["plan"](None)
            return lambda obs: spoken(act(heard(obs)))

        told, kept, wrong = converse([("p", self.CASE)], start)
        self.assertEqual(wrong, [])
        kinds = [m["type"] for m in told]
        self.assertEqual(kinds[0], "hello")
        self.assertEqual(kinds[-2:], ["terminal", "complete"])
        self.assertIsNotNone(told[1]["obs"]["rgb_png"])
        self.assertIsNone(told[2]["obs"]["rgb_png"])
        self.assertNotIn("area_mm2", json.dumps(told))
        ((label, case, body, film, waits),) = kept
        self.assertEqual(
            (label, case, len(waits)), ("p", self.CASE, kinds.count("observe"))
        )
        inside, develop = next(study.courses(self.CASE, group))
        same, reel = inside["plan"]
        self.assertEqual(body, same)
        self.assertEqual(film, develop(reel))

    def test_a_wrong_answer_ends_it_and_says_why(self):
        for reply, text in (
            (dict(GOOD, velocity_mm_s=[9, 0, 0]), "Refused command for id 0"),
            (dict(GOOD, close=1), "Refused command for id 0"),
            (dict(move=1), "Invalid policy reply for id 0"),
        ):
            with self.subTest(text=text):
                told, kept, wrong = converse(
                    [("p", self.CASE)], lambda hello: lambda obs: dict(reply)
                )
                self.assertEqual(kept, [])
                self.assertIn(text, wrong[0])

    def test_the_example_takes_the_ligament_off(self):
        case = Case(band=None, seed=5)
        _, kept, wrong = converse([("p", case)], client.InSmallBites)
        self.assertEqual(wrong, [])
        self.assertEqual(kept[0][2]["summary"]["verdict"], "completed")

    def test_the_table_has_the_published_form(self):
        act = lambda hello: lambda obs: dict(report="handoff")
        with TemporaryDirectory() as folder:
            folder, version = Path(folder), study.profile()
            cases = {"p": self.CASE}
            _, kept, _ = converse(cases.items(), act)
            label, case, body, film, _ = kept[0]
            study.record(folder, label, case, "lab", version, body, ["lab"], film)
            table = outside.table(folder, "lab", cases, version)
            self.assertEqual(table["policies"]["lab"]["episodes"], 1)
            self.assertEqual(table["policies"]["lab"]["success"], 0)
            self.assertEqual(
                report.standing(table["episodes"], table["cases"]), table["policies"]
            )
            json.dumps(table, allow_nan=False)
        for name in ("careful", "Mine", "../x", "", "a" * 41):
            with self.subTest(name=name), self.assertRaises(ValueError):
                outside.play(folder, name, cases, fd=0, output=None)


if __name__ == "__main__":
    unittest.main()
