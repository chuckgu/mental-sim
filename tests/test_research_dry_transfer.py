"""The transfer experiment changes two inputs, never a scored patient."""

import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from drillbench.studio import dry, laminotomy_four as four
from scripts.research import dry_policy, dry_transfer as t
from scripts.research import laminotomy_outside as outside
from scripts.research import laminotomy_policy as policy, laminotomy_riding as riding


def grade(success=True, harm=False, time=42.0):
    return dict(success=success, harm=harm, time_s=time)


def trials():
    return [
        dict(case=k, index=i, **grade())
        for i in range(len(t.SETTINGS))
        for k in t.labels()
    ]


def wet():
    return [
        dict(case=label, original=grade(), selected=grade())
        for label, _ in outside.practice(four.TASK)
    ]


class Selection(unittest.TestCase):
    def test_no_training_patient_repeats_a_practice_or_public_case(self):
        def identity(c):
            return (
                c.net,
                c.rise_mm,
                c.thickness_mm,
                c.below,
                c.breath_mm,
                c.breath_at,
                c.period_s,
                c.support_n_mm,
                c.lost,
            )

        people = {identity(c) for _, c in t.dry_stream.patients(train=t.N)}
        self.assertEqual(len(people), t.N)
        for make in (t.study.cases, t.outside.practice):
            self.assertFalse(people & {identity(c) for _, c in make(four.TASK)})

    def test_ties_keep_original_and_failures_cost_the_horizon(self):
        rs = trials()
        self.assertEqual(len(rs), 144)
        self.assertEqual(t.choose(rs)[0], 0)
        # A quicker handoff that does not accomplish the task cannot win.
        rs[0].update(grade(False, time=1.0))
        self.assertEqual(t.choose(rs)[0], 1)
        rs[0].update(grade(time=30.0))
        self.assertEqual(t.choose(rs)[0], 0)
        self.assertEqual(t.stats([grade(False, time=0.1)])["charged_s"], t.PLAN.limit_s)

    def test_avoid_harm_even_if_the_cost_is_fewer_successes(self):
        rs = trials()
        for r in rs:
            if r["index"] == 2:
                r.update(grade(False))
            elif r["case"] == rs[0]["case"]:
                r.update(grade(False, True))
        self.assertEqual(t.choose(rs)[0], 2)

    def test_reject_missing_repeated_practice_and_scored_training_rows(self):
        a = trials()
        for rows in (
            a[1:],
            a + [a[0]],
            [dict(a[0], case="p01.4"), *a[1:]],
            [dict(a[0], case="c01.4"), *a[1:]],
        ):
            with self.assertRaises(ValueError):
                t.choose(rows)

    def test_choice_is_recomputed_before_the_full_simulator_is_called(self):
        rs = trials()
        i, counts = t.choose(rs)
        locked = dict(
            task=dry.TASK,
            protocol_sha256=sha256(Path(t.__file__).read_bytes()).hexdigest(),
            draw=t.demos.KEY,
            patients=t.N,
            patient_key=t.study.digest(
                {name: asdict(c) for name, c in t.dry_stream.patients(train=t.N)}
            ),
            settings=list(map(asdict, t.SETTINGS)),
            counts=counts,
            selected=i,
            episodes=rs,
        )
        self.assertEqual(t.selection(locked), 0)
        with patch.object(
            t.study, "profile", side_effect=AssertionError("touched a device")
        ):
            with self.assertRaises(ValueError):
                t.wet(None, dict(locked, selected=1))
            with self.assertRaises(ValueError):
                t.wet(None, dict(locked, protocol_sha256="changed"))


class Moves(unittest.TestCase):
    def test_watch_and_open_as_before(self):
        self.assertEqual(policy.LIMITS[four.TASK].open, t.ORIGINAL.ratio)
        self.assertEqual(len(set(t.SETTINGS)), 6)
        for x in t.SETTINGS:
            a = t.Candidate(x)
            b = t.watcher(x, True)
            self.assertIsInstance(a.act, riding.Watching)
            self.assertIsInstance(b, riding.Watching)
            self.assertEqual(a.inner.limits, b.inner.limits)
            self.assertEqual(a.inner.limits.open, x.ratio)
            self.assertEqual(a.inner.on, dry_policy.Policy("follow").inner.on)
            self.assertTrue(all(b.inner.on.values()))

    def test_every_setting_advances_by_its_increment_and_reverses_direction(self):
        for x in t.SETTINGS:
            actor = t.Candidate(x).inner
            actor.bottom = 5.25
            loads = iter((1.0, 0.85, 0.7))

            def layer(first, last, depth, speed):
                actor.bottom = depth
                yield (tuple(first), tuple(last), depth, speed)
                return next(loads)

            actor.layer = layer
            steps = list(actor.thin(actor.limits.open))
            self.assertEqual(len(steps), 2 if x.ratio == 0.91 else 3)
            self.assertTrue(actor.thinning)
            for j, (a, b, d, v) in enumerate(steps, 1):
                self.assertEqual(a, tuple(policy.B if j % 2 else policy.A))
                self.assertEqual(b, tuple(policy.A if j % 2 else policy.B))
                self.assertAlmostEqual(d, 5.25 + j * x.step_mm)
                self.assertEqual(v, 2.0)


class Practice(unittest.TestCase):
    def test_compare_only_ten_paired_practice_patients(self):
        p = wet()
        self.assertFalse(t.compare(p)["improved"])
        for rows in (p[:9], [dict(p[0], case="c01.4"), *p[1:]]):
            with self.assertRaises(ValueError):
                t.compare(rows)
        for r in p:
            r["selected"] = grade(time=41.0)
        self.assertTrue(t.compare(p)["improved"])
        p[0]["selected"] = grade(False, True, 1.0)
        self.assertFalse(t.compare(p)["improved"])
        p[0]["original"] = grade(False, True, 1.0)
        self.assertEqual(t.compare(p)["joint"], 9)
        p[0]["selected"] = grade(False, False, 119.0)
        self.assertTrue(t.compare(p)["improved"])

    def test_practice_uses_one_original_or_two_distinct_variants_and_never_repeats(
        self,
    ):
        cases = [c for _, c in outside.practice(four.TASK)]
        for i in (0, 1):
            seen = []

            def courses(c, group):
                seen.append(c)
                expected = {"original", "selected"} if i else {"original"}
                self.assertEqual(group.keys(), expected)
                summary = dict(
                    **grade(),
                    verdict="completed",
                    opened_mm2=9.0,
                    report=None,
                    directives={},
                )
                for name, make in group.items():
                    p = make(c)
                    self.assertIsInstance(p, riding.Watching)
                    if name == "selected":
                        self.assertEqual(p.inner.step_mm, t.SETTINGS[i].step_mm)
                    yield {name: {"summary": summary}}, []

            with (
                TemporaryDirectory() as root,
                patch.object(t, "selection", return_value=i),
                patch.object(t.study, "profile", return_value={"code": "mock"}),
                patch.object(t.study, "courses", courses),
            ):
                a = t.wet(Path(root), {"input": "fake"})
                self.assertEqual(a["runs"], 10 if i == 0 else 20)
                self.assertEqual(t.wet(Path(root), {"input": "fake"}), a)
                self.assertEqual(seen, cases)

    def test_redistribution_is_not_a_speed_win(self):
        p = wet()
        p[0]["original"] = p[1]["selected"] = grade(False)
        for row in p:
            if row["selected"]["success"]:
                row["selected"] = grade(time=5.0)
        result = t.compare(p)
        self.assertEqual(result["joint"], 8)
        self.assertEqual(len(result["different"]), 2)
        self.assertEqual(result["gained"], [p[0]["case"]])
        self.assertEqual(result["lost"], [p[1]["case"]])
        self.assertFalse(result["improved"])


if __name__ == "__main__":
    unittest.main()
