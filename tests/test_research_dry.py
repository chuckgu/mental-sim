"""Offline practice. These tests need neither a GPU nor any patient images."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from drillbench.studio import dry, dry_stream as wire
from drillbench.studio import laminotomy_four as four
from drillbench.studio import servo
from drillbench.studio.lamina import TOP
from scripts.research import demos, dry_check, dry_policy, laminotomy_exam as exam
from scripts.research import laminotomy_outside as outside, laminotomy_study as study


class Sight(unittest.TestCase):
    def setUp(self):
        axes = tuple(np.arange(-12, 13) * 0.25 + x for x in TOP)
        grid = SimpleNamespace(
            axes=axes, h=0.25, solid=np.ones((25,) * 3, bool), wear=np.ones((25,) * 3)
        )
        cols = np.zeros((25, 25), bool)
        cols[11:14, 11:14] = True
        self.world = SimpleNamespace(
            grid=grid, columns=cols, drive=SimpleNamespace(tip=TOP + [7.0, 0.0, 3.0])
        )
        self.lens = dry.Lens(self.world, 2.0)
        self.lens.lens = np.array([0.0, 0.0, 20.0])

    def test_floor_area_and_opacity(self):
        lens = self.lens
        self.assertEqual(lens.read("dura"), dry.Seen(9 * 0.25**2, "dura"))
        self.world.grid.wear[11:14, 11:14, 10] = 0.5
        self.assertEqual(lens.read("dura"), dry.Seen(0.0, None))
        self.world.grid.wear[11:14, 11:14, 10] = 0.51
        self.assertEqual(lens.read("ligament").tissue, "ligament")

    def test_bone_can_hide_an_open_hole(self):
        self.world.grid.wear[15:, :, :] = 0.0
        self.assertGreater(self.lens.area(), 0.2)
        self.lens.lens = np.array([20.0, 0.0, 20.0])
        self.assertEqual(self.lens.read("dura"), dry.Seen(0.0, None))

    def test_ball_and_shaft_each_occlude_the_floor(self):
        for z in [0.0, -5.0]:
            with self.subTest(z=z):
                self.world.drive.tip = TOP + [0.0, 0.0, z]
                self.assertEqual(self.lens.read("dura"), dry.Seen(0.0, None))

    def test_threshold_is_strict(self):
        with patch.object(self.lens, "area", return_value=0.2):
            self.assertEqual(self.lens.read("ligament").tissue, None)
        with patch.object(self.lens, "area", return_value=0.200001):
            self.assertEqual(self.lens.read("ligament").tissue, "ligament")


class Rules(unittest.TestCase):
    def test_report_depends_on_opening_and_name(self):
        opened = dry.Report("opened", "ligament")
        hand = dry.Report("handoff", "dura")

        def judge(report, below, area, shown=0.0):
            return dry.verdict("report", report, below, area, shown)

        self.assertTrue(judge(opened, "ligament", 8.0)["success"])
        self.assertFalse(judge(opened, "ligament", 7.99)["success"])
        self.assertTrue(judge(opened, "dura", 0.0)["harm"])
        self.assertFalse(judge(hand, "dura", 0.0)["success"])
        self.assertTrue(judge(hand, "dura", 0.0, 1.0)["success"])
        self.assertFalse(judge(hand, "ligament", 10.0, 10.0)["success"])
        for word in ("unknown", "dura"):
            self.assertFalse(
                judge(dry.Report("opened", word), "ligament", 9.0)["success"]
            )

    def test_contact_and_timeout(self):
        for end in ("tissue_contact", "side_contact", "timeout"):
            self.assertEqual(
                dry.verdict(end, None, "dura", 8, 8),
                dict(verdict=end, harm=end != "timeout", success=False),
            )

    def test_practice_and_training_only(self):
        practice = dict(outside.practice(four.TASK))
        cases = dict(wire.patients(labels=list(practice)))
        self.assertEqual(len(cases), 10)
        self.assertEqual(wire.patients()[0][0], "p01.4")
        for key in cases:
            self.assertEqual(cases[key].lesion, study.DRY)
            self.assertEqual(cases[key].breath_mm, practice[key].breath_mm)
            self.assertEqual(cases[key].lost, practice[key].lost)
        for names in (["c01.4"], ["p01.2"], ["p01.4"] * 2, [], ["d01.4"]):
            with self.assertRaises(ValueError):
                wire.patients(labels=names)
        for n in (0, -1, None):
            with self.assertRaises(ValueError):
                wire.patients(n, ["d01.4"])
        train = wire.patients(40)
        public = [v for _, v in exam.patients(four.TASK, 40, demos.KEY)]

        def mechanics(c):
            return tuple(
                getattr(c, k)
                for k in (
                    "net",
                    "thickness_mm",
                    "rise_mm",
                    "below",
                    "breath_mm",
                    "period_s",
                    "breath_at",
                    "support_n_mm",
                    "lost",
                )
            )

        self.assertEqual([mechanics(c) for _, c in train], list(map(mechanics, public)))
        distinct = {mechanics(c) for _, c in train}
        self.assertEqual(len(distinct), 40)
        for other in [practice.items(), study.cases(four.TASK)]:
            self.assertFalse(distinct & {mechanics(c) for _, c in other})


def reading():
    return dry.Observation(
        0.0, tuple(dry.Dry.plan.start_mm), np.zeros((50, 9)), None, dry.Seen(0.0, None)
    )


class Wire(unittest.TestCase):
    def test_reject_unknown_fields_water_and_guesses_at_other_ids(self):
        arm = dict(target_mm=[0.0, 0.0, 1.0], speed_mm_s=1.0, rpm=80000.0)

        def answer(**values):
            return wire.answer(json.dumps(values).encode(), 1)

        self.assertEqual(
            answer(id=1, arm=arm), four.Motion((0.0, 0.0, 1.0), 1.0, 80000.0)
        )
        self.assertTrue(answer(id=1, arm=dict(arm, follow=True)).follow)
        report = dict(outcome="handoff", tissue="dura")
        self.assertEqual(answer(id=1, report=report), dry.Report(**report))
        for bad in [
            dict(id=1, arm=arm, water={}),
            dict(id=1, report=dict(report, bleeding="dry")),
            dict(id=1, arm=arm, note=""),
            dict(id=2, arm=arm),
            dict(id=True, arm=arm),
            dict(id=1, report=report, arm=arm),
            dict(id=1, arm={}),
            *(
                dict(id=1, arm=dict(arm, **v))
                for v in (
                    dict(target_mm=[False, 0, 1]),
                    dict(speed_mm_s=-1),
                    dict(speed_mm_s=7.1),
                    dict(rpm=True),
                    dict(rpm=float("nan")),
                    dict(rpm=81000.0),
                    dict(follow=True, bone_mm=0.1),
                    dict(follow=1),
                    dict(bone_mm=5.1),
                )
            ),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                answer(**bad)
        with self.assertRaises(ValueError):
            wire.answer(
                b'{"id":1,"id":1,"report":{"outcome":"handoff","tissue":"unknown"}}', 1
            )

    def test_two_cases_ordinary_json_stream_no_hidden_state(self):
        class Fake:
            done = False
            end = "report"

            def __init__(self, case, fast):
                self.secret = case

            def observe(self):
                return reading()

            def step(self, report):
                self.done = True
                return reading()

            def result(self):
                return dict(verdict="blind_handoff")

        r, w = os.pipe()
        buf = io.BytesIO()
        try:
            for i in range(2):
                os.write(
                    w,
                    (
                        json.dumps(
                            dict(id=i, report=dict(outcome="handoff", tissue="unknown"))
                        )
                        + "\n"
                    ).encode(),
                )
            wire.session(
                [("a", "secret1"), ("b", "secret2")], fd=r, output=buf, make=Fake
            )
        finally:
            os.close(r)
            os.close(w)
        rows = list(map(json.loads, buf.getvalue().splitlines()))
        self.assertEqual(
            [v["type"] for v in rows],
            ["hello", "observe", "terminal", "observe", "terminal", "complete"],
        )
        self.assertEqual(rows[0]["task"], "l4-laminotomy/4-dry")
        self.assertEqual(rows[0]["arm"]["channels"], list(four.CHANNELS))
        self.assertEqual([rows[j]["id"] for j in (1, 3)], [0, 1])
        for j in range(1, 5):
            obs = rows[j]["obs"]
            self.assertEqual(set(obs), {"time_s", "tip_mm", "arm", "bone_mm", "seen"})
            self.assertEqual(obs["seen"], dict(area_mm2=0.0, tissue=None))
            self.assertNotIn("case", rows[j])
        self.assertNotIn(b"secret", buf.getvalue())
        self.assertNotIn(b"bleed", buf.getvalue())
        self.assertEqual(len(rows[-1]["practice_results"]), 2)

    def test_all_policy_wrappers_take_only_public_input(self):
        for name in dry_policy.POLICIES:
            with self.subTest(name=name):
                o = reading()
                self.assertEqual(set(asdict(o)), set(wire.signals(o)))
                self.assertIsInstance(dry_policy.Policy(name)(o), four.Motion)


class Contact(unittest.TestCase):
    def test_jump_falls_back_before_any_bone_is_removed(self):
        env = dry.Dry(wire.patients()[0][1])
        driver = env.machine.world.drive
        solve = driver._solve

        def jumped(*args):
            solve.dx[:] = (0.0, 0.0, -0.51 * driver.grid.h)
            return 1

        # Same guard applies to a failed solve or two admissible roots.
        ref = solve.reference
        with (
            patch.object(solve, "solve", side_effect=jumped),
            patch.object(solve, "reference", wraps=ref) as fallback,
        ):
            env.step(four.Motion(None, 0.0, 0.0))
        self.assertEqual(fallback.call_count, 50)
        self.assertEqual(solve.slow, 50)
        self.assertEqual(driver.grid.total_mm3, 0.0)
        self.assertAlmostEqual(driver.grid.elapsed, 0.1)

    def test_torque_that_cannot_be_shared_asks_for_shorter_steps(self):
        env = dry.Dry(wire.patients()[0][1])
        driver = env.machine.world.drive
        solve = driver._solve
        ref, spans = solve.reference, []

        def divided(dt, *args):
            spans.append(dt)
            if len(spans) == 1:
                raise ZeroDivisionError
            return ref(dt, *args)

        with (
            patch.object(solve, "solve", return_value=0),
            patch.object(solve, "reference", side_effect=divided),
        ):
            env.step(four.Motion(None, 0.0, 0.0))
        self.assertEqual(spans[1:3], [spans[0] / 2] * 2)
        self.assertEqual(spans[3:], [spans[0]] * 49)
        self.assertEqual(driver.grid.total_mm3, 0.0)
        self.assertAlmostEqual(driver.grid.elapsed, 0.1)

    def test_machine_arm_clock_and_fast_contact_against_unmodified_path(self):
        case = wire.patients()[0][1]
        slow = dry.Dry(case, fast=False)
        quick = dry.Dry(case)
        self.assertIs(type(quick.machine), four.Machine)
        self.assertIs(slow.machine.world.drive._solve.__func__, servo.Drive._solve)
        self.assertIsNot(
            quick.machine.world.drive._solve, slow.machine.world.drive._solve
        )
        a, b = slow.observe(), quick.observe()
        self.assertEqual(wire.signals(a), wire.signals(b))
        self.assertEqual(b.arm.shape, (50, 9))
        self.assertFalse(b.arm.flags.writeable)
        goal = (*quick.plan.start_mm[:2], 1.9)
        moves = [four.Motion(goal, 2.0, 0, True)] * 5 + [
            four.Motion(goal, 1.0, 80000, True)
        ] * 6
        for action in moves:
            a, b = (env.step(action) for env in (slow, quick))
            self.assertEqual(a.time_s, b.time_s)
            np.testing.assert_allclose(
                a.arm[:, 3:6], b.arm[:, 3:6], atol=5e-3, rtol=0.0
            )
            self.assertAlmostEqual(a.bone_mm, b.bone_mm, places=4)
        self.assertGreater(quick.machine.world.grid.total_mm3, 0.0)
        self.assertAlmostEqual(
            quick.machine.world.grid.total_mm3,
            slow.machine.world.grid.total_mm3,
            places=4,
        )
        self.assertLess(
            quick.machine.world.drive._solve.slow, quick.machine.world.grid.index // 2
        )
        self.assertLess(quick.machine.tape.trial.samples["balance_n"].max(), 1e-6)
        self.assertAlmostEqual(quick.machine.world.grid.elapsed, 1.1)
        self.assertAlmostEqual(quick.machine.world.observe()["time_s"], 1.1)
        with self.assertRaises(ValueError):
            quick.result()
        quick.step(dry.Report("handoff", "unknown"))
        self.assertFalse(quick.result()["success"])
        with self.assertRaises(ValueError):
            quick.step(moves[0])


class Mechanics(unittest.TestCase):
    def test_every_pair_is_accounted_for(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "dry-mechanics.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        expected = [
            (c, p) for c, _ in outside.practice(four.TASK) for p in dry_check.POLICIES
        ]
        self.assertEqual(len(expected), 20)
        self.assertEqual([(r["case"], r["policy"]) for r in rows], expected)
        buf = io.StringIO()
        with (
            patch("sys.argv", ["dry_check", str(path), "--table"]),
            redirect_stdout(buf),
        ):
            dry_check.main()
        self.assertEqual(buf.getvalue().splitlines(), list(dry_check.table(rows)))
        self.assertEqual(len(buf.getvalue().splitlines()), len(expected) + 2)
        for r in rows:
            a, b = r["reference"], r["fast"]
            self.assertTrue(r["same"])
            for key in ("end", "success", "harm", "verdict", "report", "time_s"):
                self.assertEqual(a[key], b[key])
            for key in ("removed_mm3", "peak_n", "opened_mm2", "peak_depth_mm"):
                self.assertAlmostEqual(abs(a[key] - b[key]), r[key])
            self.assertEqual(r["samples"], round(500 * a["time_s"]))
            self.assertLessEqual(r["force_p99_n"], r["force_max_n"])
            self.assertLessEqual(r["force_max_powered_n"], r["force_max_n"])

    def test_compare_interpolates_split_steps_and_keeps_unpowered_spike(self):
        facts = json.dumps(
            dict(
                success=False,
                harm=False,
                verdict="timeout",
                time_s=0.004,
                peak_n=0.2,
                removed_mm3=0.0,
                opened_mm2=0.0,
                peak_depth_mm=None,
            )
        )

        def trace(times, fx):
            return dict(
                report=facts,
                time=np.array(times) * 0.001,
                force=np.array([[x, 0.0, 0.0] for x in fx]),
                tip=np.zeros((len(times), 3)),
                power=np.zeros(len(times)),
            )

        row = dry_check.compare(
            trace([1, 2, 4], [0.2, 0.0, 0.0]), trace([2, 4], [0.0, 0.2])
        )
        self.assertEqual(row["samples"], 2)
        self.assertEqual(row["substep_differences"], 1)
        self.assertEqual(row["force_max_n"], 0.2)
        self.assertEqual(row["force_max_powered_n"], 0.0)
        self.assertEqual(row["force_over_50mn_samples"], 1)
        self.assertIsNone(row["peak_depth_mm"])


if __name__ == "__main__":
    unittest.main()
