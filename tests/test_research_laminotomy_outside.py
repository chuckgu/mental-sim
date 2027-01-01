"""An outside policy meets the same episodes as a policy inside the program."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from drillbench.studio.eye import pixel
from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_two as two
from drillbench.studio.laminotomy import PLAN, TASK, Case, Command, Laminotomy
from drillbench.studio.laminotomy import Report
from drillbench.studio.laminotomy_stream import CAMERA, FORMAT, answer, session
from drillbench.studio.occult import Control
from drillbench.studio.wound import Lesion
from examples.research import laminotomy as client
from scripts.research import laminotomy_outside as outside
from scripts.research import laminotomy_policy as policy
from scripts.research import laminotomy_study as study

GOOD = dict(
    id=4,
    arm=dict(target_mm=[1.0, 0, -2.5], speed_mm_s=2.5, rpm=80000.0),
    water=dict(
        mouth_mm=[1.75, -2.43, 0.8],
        height_cm=50.0,
        valve=True,
        vacuum_mmhg=-80.0,
        irrigation=True,
    ),
)


def line(value):
    return json.dumps(value).encode()


class Replies(unittest.TestCase):
    def test_a_command_and_a_report(self):
        c = answer(line(dict(GOOD, note="cut")), 4)
        self.assertIsInstance(c, Command)
        self.assertEqual(c.arm.target_mm, (1.0, 0.0, -2.5))
        self.assertEqual((c.water.height_cm, c.note), (50.0, "cut"))
        still = dict(GOOD, arm=dict(target_mm=None, speed_mm_s=0.0, rpm=0.0))
        self.assertIsNone(answer(line(still), 4).arm.target_mm)
        said = dict(outcome="handoff", tissue="dura", bleeding="unchecked")
        self.assertEqual(answer(line(dict(id=4, report=said)), 4), Report(**said))

    def test_everything_else_is_refused(self):
        arm, water = GOOD["arm"], GOOD["water"]
        said = dict(outcome="opened", tissue="ligament", bleeding="dry")
        bad = [
            dict(GOOD, id=5),
            dict(GOOD, id=True),
            dict(GOOD, extra=1),
            dict(GOOD, note="x" * 81),
            dict(id=4, arm=arm),
            dict(GOOD, arm=dict(arm, force_n=3)),
            dict(GOOD, arm=dict(arm, target_mm=[0, 0])),
            dict(GOOD, arm=dict(arm, target_mm=[0, 0, "1"])),
            dict(GOOD, arm=dict(arm, speed_mm_s=float("nan"))),
            dict(GOOD, water=dict(water, valve=1)),
            dict(GOOD, water=dict(water, drill_stop=True)),
            dict(GOOD, water=dict(water, mouth_mm=[0, 0, 70])),
            dict(id=4, report=dict(said, tissue="bone")),
            dict(id=4, report=dict(outcome="opened")),
            dict(GOOD, report=said),
            [4],
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "id 4"):
                answer(line(value), 4)
        for raw in (b"", b"\xfe", b'{"id":4,"id":4}'):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "id 4"):
                answer(raw, 4)

    def test_the_client_projects_like_the_program(self):
        points = np.array([[0, 0, 0], [3.5, -2, 0], [-4, 2.9, -6.5], [1, 5, 4.0]])
        mine = [client.pixel(p, json.loads(json.dumps(CAMERA))) for p in points]
        np.testing.assert_allclose(mine, pixel(points), atol=1e-6)

    def test_practice_stays_away_from_the_evaluation(self):
        mine, theirs = dict(outside.practice()), dict(study.cases())
        self.assertEqual(len(mine), 10)
        self.assertFalse(mine.keys() & theirs.keys())
        for case in mine.values():
            for other in theirs.values():
                same = sum(
                    getattr(case, k) == getattr(other, k)
                    for k in ("rise_mm", "r_out", "offset_ms", "seed")
                )
                self.assertEqual(same, 0)

    def test_results_say_which_version_they_belong_to(self):
        def play(folder, agent, cases, labels, *, task, **pipes):
            return dict(task=task, policies={}, cases=sorted(cases))

        for task, name, first in (
            (TASK, "lab.practice.json", "p01"),
            (two.TASK, "lab.practice-2.json", "p01.2"),
        ):
            with (
                self.subTest(task),
                TemporaryDirectory() as folder,
                mock.patch.object(outside, "play", play),
                mock.patch.object(outside.report, "markdown", lambda rows: ""),
            ):
                args = dict(agent="lab", practice=True, case=None)
                args |= dict(orders=False, timeout=None)
                with open(os.devnull) as source, mock.patch("sys.stdin", source):
                    outside.evaluate(
                        SimpleNamespace(folder=Path(folder), task=task, **args)
                    )
                body = json.loads((Path(folder) / name).read_text())
                self.assertEqual((body["task"], body["cases"][0]), (task, first))

    def test_a_reference_name_cannot_be_taken(self):
        for name in ("careful", "Mine", "../x", "", "a" * 41):
            with self.subTest(name=name), self.assertRaises(ValueError):
                outside.named(name)
        self.assertEqual(outside.named("lab-v1.2"), "lab-v1.2")


def converse(cases, make, start, task=TASK):
    """A session with a policy in a thread. Returns messages and stored episodes."""
    ask, say = os.pipe(), os.pipe()
    heard, kept, wrong = [], [], []

    def simulate():
        with os.fdopen(say[1], "wb") as out:
            try:
                keep = lambda *stored: kept.append(stored)
                pipes = dict(fd=ask[0], output=out, timeout=20.0)
                session(cases, make, keep, task=task, **pipes)
            except ValueError as fault:
                wrong.append(str(fault))

    thread = Thread(target=simulate)
    thread.start()
    with os.fdopen(say[0], "rb") as source, os.fdopen(ask[1], "wb") as answers:
        for raw in source:
            m = json.loads(raw)
            heard.append(m)
            if m["type"] == "observe":
                if m["obs"]["time_s"] == 0.0:
                    act = start()
                answers.write(line(dict(act(m["obs"]), id=m["id"])) + b"\n")
                answers.flush()
    thread.join()
    os.close(ask[0])
    return heard, kept, wrong


def spoken(reply):
    """What a policy inside the program would have to send."""
    if isinstance(reply, Report):
        parts = ("outcome", "tissue", "bleeding")
        return dict(report={k: getattr(reply, k) for k in parts})
    a, w = reply.arm, reply.water
    return dict(
        arm=dict(target_mm=a.target_mm, speed_mm_s=a.speed_mm_s, rpm=a.rpm),
        water={k: getattr(w, k) for k in GOOD["water"]},
        note=reply.note,
    )


class Short(policy.Careful):
    """The reference policy, called back after a second and a half."""

    def __call__(self, o):
        if o.time_s > 1.45:
            return Report("handoff", "unknown")
        return super().__call__(o)


def seen(obs):
    """An observation as the reference policies expect it."""
    keys = ("time_s", "height_cm", "irrigation", "valve", "vacuum_mmhg")
    return SimpleNamespace(
        **{k: obs[k] for k in keys},
        tip_mm=tuple(obs["tip_mm"]),
        mouth_mm=tuple(obs["mouth_mm"]),
        arm=np.array(obs["arm"]),
        image=client.picture(obs),
    )


class Pipe(unittest.TestCase):
    def test_the_record_is_the_same_as_inside(self):
        case = Case(rise_mm=0.6, lesion=Lesion(49.1), seed=7)

        def start():
            act = Short()
            return lambda obs: spoken(act(seen(obs)))

        heard, kept, wrong = converse([("d", case)], Laminotomy, start)
        self.assertEqual(wrong, [])
        kinds = [m["type"] for m in heard]
        self.assertEqual(kinds[0], "hello")
        self.assertEqual(kinds[-2:], ["terminal", "complete"])
        self.assertEqual(set(kinds[1:-2]), {"observe"})
        self.assertEqual(heard[0]["format"], FORMAT)
        self.assertEqual(heard[-2]["end"], "report")
        # Nothing beyond the published observation, and no name of the case.
        known = {"time_s", "tip_mm", "arm", "mouth_mm", "height_cm"}
        known |= {"irrigation", "valve", "vacuum_mmhg"}
        for m in heard[1:-2]:
            self.assertEqual(m.keys(), {"type", "episode", "id", "obs"})
            self.assertEqual(m["obs"].keys(), known | {"rgb_png"})
        self.assertEqual(heard[-2].keys(), {"type", "episode", "end", "obs"})
        self.assertEqual(heard[-2]["obs"].keys(), known)

        ((label, given, body, film, waits),) = kept
        self.assertEqual((label, given), ("d", case))
        self.assertEqual(len(film), len(waits))
        short = {"short": lambda case: Short()}
        inside, _ = next(study.courses(case, short, True))
        inside = inside["short"]
        for b in (body, inside):
            b["summary"].pop("wall_s")
        self.assertEqual(body["seen"], inside["seen"])
        self.assertEqual(json.dumps(body["trace"]), json.dumps(inside["trace"]))
        self.assertEqual(json.dumps(body["summary"]), json.dumps(inside["summary"]))

    def test_an_outside_policy_follows_the_breath(self):
        # Above the bone, so that only the breath moves the arm.
        case, still = four.Case(breath_mm=1.3, breath_at=0.1, seed=7), PLAN.start_mm
        end = Report("handoff", "unknown")

        def tells(obs):
            if obs["time_s"] > 0.75:
                return spoken(end)
            read.append(obs["bone_mm"])
            arm = dict(target_mm=still, speed_mm_s=6.0, rpm=0.0, follow=True)
            return dict(arm=arm, water=GOOD["water"])

        def knows(case):
            arm = four.Motion(still, 6.0, 0.0, follow=True)
            water = Control(**{**GOOD["water"], "mouth_mm": (1.75, -2.43, 0.8)})
            return lambda o: end if o.time_s > 0.75 else Command(arm, water)

        read = []
        heard, kept, wrong = converse(
            [("d", case)], four.Laminotomy, lambda: tells, four.TASK
        )
        self.assertEqual(wrong, [])
        self.assertEqual(heard[0]["arm"]["channels"], list(four.CHANNELS))
        self.assertEqual(heard[0]["marker"]["rate_hz"], four.RATE)
        self.assertEqual(heard[-2]["end"], "report")
        inside, _ = next(study.courses(case, {"rides": knows}, True))
        trace = inside["rides"]["trace"]
        self.assertEqual(json.dumps(kept[0][2]["trace"]), json.dumps(trace))
        self.assertGreater(max(read) - min(read), 0.3)
        self.assertGreater(trace[-1]["bone_mm"], 0.3)
        self.assertGreater(trace[-1]["taken_mm"], 0.3)

    def test_a_refused_command_ends_the_run_with_its_reason(self):
        far = dict(GOOD, water=dict(GOOD["water"], mouth_mm=[6.5, 0, -2]))
        _, kept, wrong = converse([("d", Case())], Laminotomy, lambda: lambda o: far)
        self.assertEqual(kept, [])
        self.assertRegex(wrong[0], "id 0: .*tissue around the bone")


if __name__ == "__main__":
    unittest.main()
