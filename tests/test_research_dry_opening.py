"""The CT controller has a lens, an encoder and a fallible reading of a plane."""

from contextlib import redirect_stdout
import io
import itertools
from types import SimpleNamespace
import unittest

import numpy as np

from drillbench.studio import dry, dry_lamina as ct, dry_stream as wire
from drillbench.studio.laminotomy_four import Motion
from scripts.research import dry_lamina_study as study, dry_opening as area
from scripts.research import dry_pairs, dry_shapes


class Estimate(unittest.TestCase):
    def test_shadow_matches_projection_of_the_near_end(self):
        self.assertAlmostEqual(area.LENGTH, 6.3)
        for end in ct.LENSES:
            self.assertAlmostEqual(area.shadow(6, end), 2.65, delta=0.01)
            self.assertAlmostEqual(area.shadow(9, end), 3.98, delta=0.01)
            reading = ct.Reading(9, 0, 18)
            self.assertAlmostEqual(
                area.estimate(3.0, reading, end), 3 * 6.3 / (6.3 - 3.98), delta=0.02
            )
            self.assertEqual(area.estimate(0.0, reading, end), 0.0)
            self.assertEqual(area.estimate(0.0, reading, end, level_depth=12), 0.0)

    def test_level_pass_begins_at_the_thin_end(self):
        def total(eye, angle, depth=9.0):
            return area.estimate(2.0, ct.Reading(9, 0, angle), eye, level_depth=depth)

        self.assertGreater(total("head", 18), total("tail", 18))
        self.assertAlmostEqual(total("head", 18), total("tail", -18))
        self.assertAlmostEqual(total("head", 0), total("tail", 0))
        self.assertLess(total("head", 18, 8.5), total("head", 18, 9.5))

    def test_opposite_does_not_count_overlap_twice_or_fill_unseen_centre(self):
        self.assertEqual(area.together(3, 2, 6), 3)
        self.assertTrue(3 < area.together(3, 2, 7) < 5)
        self.assertEqual(area.together(3, 2, 7.2), 5)
        self.assertEqual(area.together(3, 2, 9), 5)
        self.assertEqual(area.together(0, 0, 9), 0)

    def test_known_depth_subtracts_the_marker_and_ignores_the_idle_burr(self):
        agent = dry_shapes.policy("peek", ct.Reading(9, 0, 18), rule="estimate")
        arm = np.zeros((50, 9))
        arm[:, 2] = -10
        arm[-1, [2, 6, 8]] = [-6, 80000, 0.7]
        agent.floor.observe(
            dry.Observation(4.5, (0, 0, 0), arm, None, dry.Seen(2.0, "ligament"))
        )
        self.assertAlmostEqual(agent.floor.low, -6.7)
        self.assertAlmostEqual(
            agent.floor.estimate(0.65),
            area.estimate(2.0, ct.Reading(9, 0, 18), "tail", level_depth=9.0),
        )

    def test_first_widening_is_identical_then_the_stop_rules_can_disagree(self):
        for name in ("wary", "peek"):
            for rule in area.RULES:
                pol = dry_shapes.policy(
                    name, ct.Reading(9, 0, 18), lens="head", rule=rule
                )
                pol.floor.seen = dry.Seen(3.5, "ligament")
                pol.inner.surface = 0.0
                pol.inner.bottom = 9.0
                pol.inner.o = SimpleNamespace(tip_mm=(0.0, 0.0, 5.5))
                pol.floor.low = -7.35
                self.assertEqual(next(pol.inner.widen(0.6)).arm.rpm, 80000)
                pol.inner.widened = True
                cmd = next(pol.inner.widen(0.3))
                if rule in ("once", "estimate"):
                    self.assertEqual((cmd.outcome, cmd.tissue), ("opened", "ligament"))
                elif rule == "opposite":
                    self.assertEqual(pol.floor.move, ct.MoveLens("tail"))
                    self.assertEqual(cmd.arm.rpm, 0)
                else:
                    self.assertEqual(cmd.arm.rpm, 80000)
                pol.floor.seen = dry.Seen(1.0, "dura")
                self.assertEqual(next(pol.inner.widen(0.3)).outcome, "handoff")


class Opposite(unittest.TestCase):
    def test_only_a_standalone_move_in_an_active_ct_episode(self):
        line = b'{"id":4,"lens":"head"}'
        with self.assertRaises(ValueError):
            wire.answer(line, 4)
        with self.assertRaises(ValueError):
            wire._answer(line, 4, first_lens=True)
        for bad in (b'{"id":4,"lens":"x"}', b'{"id":4,"lens":"head","arm":{}}'):
            with self.assertRaises(ValueError):
                wire._answer(bad, 4, switch=True)
        self.assertEqual(
            wire._answer(line, 4, switch=True), (ct.MoveLens("head"), None)
        )

    def test_mechanical_interlocks_and_ten_seconds_of_breathing(self):
        _, case = ct.draw(wire.patients(), "034-L4-L", None)[0]
        with redirect_stdout(io.StringIO()):
            env = ct.Lamina(case)
            obs = env.step(Motion())
            with self.assertRaises(ValueError):
                env.step(ct.MoveLens("tail"))
            with self.assertRaises(ValueError):
                env.choose_lens("head")
            drive = env.machine.world.drive
            drive.rpm = 50.0
            with self.assertRaises(ValueError):
                env.step(ct.MoveLens("head"))
            drive.rpm = 0.0
            away = drive.tip[2]
            drive.tip[2] = ct.TOP[2]
            with self.assertRaises(ValueError):
                env.step(ct.MoveLens("head"))
            drive.tip[2] = away
            self.assertEqual(env.time_s, obs.time_s)
            before = len(env.machine.bone)
            new = env.step(ct.MoveLens("head"))
        self.assertAlmostEqual(new.time_s - obs.time_s, 10.0)
        self.assertEqual(len(env.machine.bone) - before, 5000)
        env.step(dry.Report("handoff", "unknown"))
        result = env.result()
        self.assertEqual(result["lens"], "tail")
        self.assertEqual(result["final_lens"], "head")
        self.assertEqual(len(result["lens_moves"]), 1)
        self.assertIsNone(result["first_open_s"])


class Branches(unittest.TestCase):
    def test_different_actions_start_from_the_identical_observed_state(self):
        class Run:
            def __init__(self):
                self.path = []
                self.done = False

            def step(self, m):
                if isinstance(m, dry.Report):
                    self.done = True
                    return
                self.path.append(m.speed_mm_s)
                return sum(self.path)

            def result(self):
                return tuple(self.path)

        class Agent:
            def __init__(self, n):
                self.n = n
                self.inputs = []

            def __call__(self, x):
                self.inputs.append(x)
                if len(self.inputs) == 1:
                    return Motion(speed_mm_s=1.0)
                if len(self.inputs) == 2:
                    return Motion(speed_mm_s=self.n)
                return dry.Report("handoff", "unknown")

        agents = {n: Agent(n) for n in (2.0, 3.0, 5.0)}
        data = dry_pairs._play(Run(), agents, 0.0)
        for n, agent in agents.items():
            self.assertEqual(data[n], (1.0, n))
            self.assertEqual(agent.inputs, [0.0, 1.0, 1.0 + n])

    def test_the_two_conditions_are_the_cli_practice_cases(self):
        samples = dict(study.specimens("development"))
        cases = wire.patients(labels=["p01.4", "p02.4"])
        self.assertEqual(len(samples), 28)
        self.assertEqual([c.support_n_mm for _, c in cases], [7.0, 4.0])
        for site in {s for s, _ in samples}:
            for label, specimen in ct.draw(cases, site, None):
                self.assertEqual(samples[site, label], specimen)


def example_rows():
    return [
        dict(
            lamina=f"{person:03d}-L4-{side}",
            case=case,
            policy=motion,
            lens=lens,
            rule=rule,
            success=rule != "once",
            harm=False,
            time_s=40.0,
        )
        for person, side, case, (motion, lens) in itertools.product(
            range(7), "LR", study.CASES, study.ARMS
        )
        for rule in study.rules("development").get(motion, (None,))
    ]


class Lock(unittest.TestCase):
    def test_selection_prefers_fewer_harms_then_more_success_then_speed(self):
        rows = example_rows()
        for row in rows:
            if row["rule"] == "visible":
                row.update(harm=True, success=False)
            if row["rule"] == "once":
                row.update(time_s=1)
            if row["rule"] == "opposite":
                row.update(time_s=39 if row["policy"] == "wary" else 41)
        self.assertEqual(study.select(rows), dict(wary="opposite", peek="estimate"))
        for row in rows:
            if row["rule"] == "opposite" and row["policy"] == "wary":
                row.update(harm=True, success=False)
                break
        self.assertEqual(study.select(rows)["wary"], "estimate")

    def test_two_sides_and_both_views_count_as_one_ct(self):
        rows = example_rows()
        for r in rows:
            if r["rule"] == "visible" and r["lamina"].startswith("002"):
                r.update(harm=True, success=False)
            elif (
                r["rule"] == "estimate"
                and r["lamina"].startswith("003")
                and r["case"] == "p02.4"
            ):
                r.update(harm=True, success=False)
        table = study.summary(rows, "development", study.rules("development"))
        self.assertEqual(study.contrast(table, "wary"), dict(less=1, equal=5, more=1))
        self.assertEqual(
            next(r["harm"] for r in table if r["rule"] == "visible"), 1 / 7
        )
        self.assertEqual(
            next(r["harm"] for r in table if r["rule"] == "estimate"), 1 / 14
        )

    def test_only_complete_pairs_and_a_single_selected_rule_are_accepted(self):
        rows = example_rows()
        for bad in (
            rows[1:],
            rows + [rows[0]],
            rows[1:] + [dict(rows[0], case="p03.4")],
            rows[1:] + [dict(rows[0], lamina="extra")],
            rows[1:] + [dict(rows[0], harm=True)],
        ):
            with self.assertRaises(ValueError):
                study.select(bad)
        for choice in (None, {"wary": "once"}, {"wary": "once", "peek": "new"}):
            with self.assertRaises(ValueError):
                study.rules("evaluation", choice)
        self.assertEqual(
            study.rules("evaluation", dict(wary="opposite", peek="estimate")),
            dict(
                wary=("visible", "estimate", "opposite"), peek=("visible", "estimate")
            ),
        )
