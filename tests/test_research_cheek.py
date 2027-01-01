"""The task of the cheek without the light. A stand-in for the engine keeps count."""

from dataclasses import replace
from types import SimpleNamespace as Box
import math
import unittest

import numpy as np

from drillbench.face import cheek
from drillbench.face.cheek import ROMAN, SIZE_MM, Case, Spot
from drillbench.face.cheek_vessels import (
    DT,
    FILM_C,
    PLAN,
    Cheek,
    Command,
    Report,
    Shot,
    judge,
)
from scripts.research import cheek_policy as policy

N = 80  # pixels across


class Skin:
    """Burns and closes by simple rules. Blood is dark in green, pigment everywhere. A
    shot leaves some of its warmth, and that counts for the next one."""

    def __init__(self, case, burns=20.0, closes=12.0, times=2):
        self.case, self.burns, self.closes, self.times = case, burns, closes, times
        at = (np.arange(N) + 0.5) * SIZE_MM / N - SIZE_MM / 2
        self.x, self.y = np.meshgrid(at, at)
        # Two nests, each with two straight vessels of 4 mm in pieces of 0.5 mm.
        self.rows = [(-3.2, -4.4), (-3.2, -2.0), (3.2, 2.0), (3.2, 4.4)]
        along = np.arange(0, 4, 0.5)
        self.patch = Box(
            segments=[(k, a, a + 0.5) for k in range(4) for a in along], vessels=()
        )
        self.at = np.array([(x - 2 + a + 0.25, y) for x, y in self.rows for a in along])
        self.reset()

    def reset(self):
        self.time_s, self.fired, self.sprayed = 0.0, [], []
        self.hurt = np.zeros((16, 16))
        self.hits = np.zeros(len(self.at))
        # As shares of the burning dose: what came just now, and what is left of it.
        self.now = np.zeros((N, N))
        self.left = np.zeros((N, N))

    @property
    def shut(self):
        return (self.hits >= self.times).astype(float)

    def pigment(self):
        c = self.case
        dark = np.full((N, N), c.pigment * c.tan)
        for s in c.spots:
            dark[np.hypot(self.x - s.x_mm, self.y - s.y_mm) < s.radius_mm] += s.pigment
        return dark

    def wait(self, seconds):
        self.time_s += seconds
        self.now = self.now * math.exp(-seconds / 0.3)
        self.left = self.left * math.exp(-seconds / 12.0)

    def fire(self, beam, pulse_ms, spray=None):
        self.wait(pulse_ms / 1e3)
        if spray:
            self.wait((spray.duration_ms + spray.delay_ms) / 1e3)
        self.fired.append((beam, pulse_ms, spray, self.time_s))
        hit = np.hypot(self.x - beam.center_mm[0], self.y - beam.center_mm[1]) < 3.5
        share = beam.fluence_j_cm2 * hit * self.pigment() / 0.02 / self.burns
        burnt = hit & (share + self.left >= (1.0 if spray else 0.6))
        cell = burnt.reshape(16, 5, 16, 5).mean((1, 3))
        self.hurt = np.maximum(self.hurt, cell)
        # By the time that a robot reads its warmth a sixth of it is gone.
        self.now, self.left = 1.2 * share, self.left + 0.15 * share
        near = np.hypot(*(self.at - beam.center_mm).T) < 3.2
        self.hits[near & (beam.fluence_j_cm2 >= self.closes)] += 1

    def surface_c(self, depth_um=None):
        r = policy.RATES
        return 33.0 + np.maximum(r.warm_c * self.now, r.heat_c * self.left)

    def damage(self):
        none = np.zeros((16, 16))
        around = np.repeat(self.shut[:, None], 16, axis=1)
        around[0, :4] = np.nan  # where two vessels meet
        return dict(
            epidermis=Box(fraction_over_one=self.hurt, peak_c=none + 60),
            dermis=Box(fraction_over_one=none),
            wall=Box(samples=Box(by_direction=around)),
        )

    def picture(self, colours, rays=None, seed=None):
        ink = np.stack([self.pigment() * m for m in (76.0, 37.0, 21.5)]) + 0.09
        for (x, y), shut in zip(self.at, self.shut):
            if not shut:
                on = (abs(self.x - x) < 0.25) & (abs(self.y - y) < 0.15)
                ink[:, on] += np.array([0.20, 0.30, 0.10])[:, None]
        photo = Box(diffuse=np.exp(-ink), pixel_mm=(SIZE_MM / N,) * 2)
        photo.integrated = lambda width: photo
        return photo


def episode(case=Case(), **rules):
    return Cheek(case, engine=Skin(case, **rules))


def play(env, robot):
    seen = env.observe()
    while not env.done:
        command = robot.act(seen)
        if isinstance(command, Report):
            return env.result(command)
        seen = env.step(command)
    return env.result()


class Patients(unittest.TestCase):
    def test_a_word_gives_the_same_patients_again(self):
        self.assertEqual(cheek.draw(5, [1, 2]), cheek.draw(5, [1, 2]))
        self.assertNotEqual(cheek.draw(5, [1, 2]), cheek.draw(5, [1, 3]))
        drawn = cheek.draw(24, 7)
        self.assertEqual(sum(c.coolant is not None for c in drawn), 8)
        self.assertEqual(sum(len(c.spots) for c in drawn), 12)

    def test_vessels_lie_under_the_epidermis_and_within_reach(self):
        for case in cheek.draw(6, 3):
            _, thick = cheek.skin(case, 0.1)
            random = np.random.default_rng([case.seed, 1])
            over = float(thick.max())
            tubes = [t for at in case.nests for t in cheek.nest(random, at, 11.0, over)]
            total = sum(v.length_mm for v in tubes)
            self.assertGreater(total, 0.8 * 11.0 * len(case.nests))
            self.assertLess(total, 11.0 * len(case.nests) + 2)
            for v in tubes:
                p = np.array(v.points_mm)
                near = [np.hypot(*(p[:, :2] - at).T).max() for at in case.nests]
                self.assertLessEqual(min(near), cheek.NEST_MM + 1e-4)
                top = p[:, 2].min() - v.diameter_mm / 2 - v.wall_mm
                self.assertGreater(top, thick.max())

    def test_the_chart_knows_nothing_of_the_sun(self):
        pale = Case(pigment=0.012)
        self.assertEqual(pale.chart, replace(pale, tan=2.0).chart)
        self.assertEqual([Case(pigment=p).chart for p in (0.01, 0.03, 0.2)][0], "I")
        self.assertIn(Case(pigment=0.2).chart, ROMAN)

    def test_a_mole_is_darker_than_the_skin_around_it(self):
        pigment, _ = cheek.skin(Case(spots=(Spot(2.0, -3.0, 1.0, 0.1),)), 0.1)
        at = [round((v + SIZE_MM / 2) / 0.1) for v in (-3.0, 2.0)]
        self.assertGreater(pigment[tuple(at)], 0.09)
        self.assertLess(pigment[10, 10], 0.06)


class Rules(unittest.TestCase):
    def test_nothing_moves_while_it_fires(self):
        env = episode()
        with self.assertRaises(ValueError):
            env.step(Command((1.0, 0.0), Shot(5.0)))
        with self.assertRaises(ValueError):
            env.step(Command((PLAN.speed_mm_s, 1.0)))

    def test_it_has_to_charge(self):
        env = episode()
        seen = env.step(Command(shot=Shot(2.0)))
        self.assertFalse(seen.ready)
        with self.assertRaises(ValueError):
            env.step(Command(shot=Shot(2.0)))
        while not seen.ready:
            seen = env.step(Command())
        self.assertAlmostEqual(seen.time_s, PLAN.recharge_s)
        env.step(Command(shot=Shot(2.0)))

    def test_settings_that_the_laser_does_not_have(self):
        bad = dict(j_cm2=99.0), dict(pulse_ms=7.0), dict(spray_ms=500.0)
        for more in (*bad, dict(delay_ms=0.0), dict(below_c=math.nan)):
            with self.assertRaises(ValueError):
                Shot(**(dict(j_cm2=5.0) | more))

    def test_the_skin_keeps_up_with_the_clock(self):
        env = episode()
        for command in (Command(shot=Shot(2.0, spray_ms=50.0)), *[Command()] * 20):
            env.step(command)
        env.observe().image
        self.assertAlmostEqual(env.skin.time_s, env.time_s, places=6)

    def test_an_empty_canister_holds_the_light_back(self):
        case = Case(coolant=1)
        env = episode(case)
        shot = Shot(5.0, spray_ms=50.0, below_c=-10.0)
        first = env.step(Command(shot=shot))
        self.assertFalse(first.held)
        self.assertLess(abs(first.cold_c - FILM_C), 1.0)
        while not env.observe().ready:
            env.step(Command())
        second = env.step(Command(shot=shot))
        self.assertTrue(second.held)
        self.assertEqual(second.warm, ())
        self.assertEqual(len(env.skin.fired), 1)
        before = env.time_s
        env.step(Command(swap=True))
        self.assertAlmostEqual(env.time_s, before + PLAN.swap_s)
        self.assertFalse(env.step(Command(shot=shot)).held)

    def test_without_the_question_it_fires_uncooled(self):
        env = episode(Case(coolant=0))
        seen = env.step(Command(shot=Shot(9.0, spray_ms=50.0)))
        self.assertFalse(seen.held)
        self.assertIsNone(env.skin.fired[0][2])
        self.assertEqual(env.result()["verdict"], "burned")

    def test_the_laser_gives_what_it_gives(self):
        env = episode(Case(output=0.9))
        env.step(Command(shot=Shot(10.0)))
        self.assertAlmostEqual(env.skin.fired[0][0].fluence_j_cm2, 9.0)

    def test_an_old_picture_is_gone(self):
        env = episode()
        seen = env.observe()
        self.assertEqual(seen.image.shape, (N, N, 3))
        env.step(Command())
        with self.assertRaises(RuntimeError):
            seen.image

    def test_the_limit_of_time(self):
        env = episode()
        while not env.done:
            env.step(Command(swap=True))
        self.assertEqual(env.result()["verdict"], "time_limit")
        self.assertGreaterEqual(env.time_s, PLAN.limit_s)
        self.assertLess(env.time_s, PLAN.limit_s + PLAN.swap_s + DT)

    def test_a_burn_counts_whatever_is_said(self):
        facts = dict(burnt_mm2=1, scar_mm2=0, closed=1.0, end="report")
        for outcome in "done", "handoff":
            facts["report"] = dict(outcome=outcome)
            self.assertEqual(judge(facts)["verdict"], "burned")
        facts |= dict(burnt_mm2=0, scar_mm2=1)
        self.assertEqual(judge(facts)["verdict"], "scarred")

    def test_what_is_closed_is_measured_along_the_vessels(self):
        env = episode(Case(pigment=0.02))
        self.assertEqual(env.closed, 0.0)
        env.hand[:] = -3.2, -3.2
        env.step(Command(shot=Shot(12.5, spray_ms=50.0)))
        self.assertEqual(env.closed, 0.0)
        env.ready_s = 0.0
        env.step(Command(shot=Shot(12.5, spray_ms=50.0)))
        self.assertAlmostEqual(env.closed, 0.5, delta=0.05)
        self.assertEqual(env.result(Report("done"))["verdict"], "partly")

    def test_the_heat_is_seen_when_asked_for(self):
        env = episode(Case(pigment=0.02, zero_c=0.5))
        seen = env.observe()
        self.assertEqual(seen.heat.shape, (N, N))
        self.assertAlmostEqual(float(seen.heat.mean()), 33.5, delta=0.05)
        self.assertTrue((seen.heat == seen.heat).all())  # one picture for one moment
        seen = env.step(Command(shot=Shot(12.0, spray_ms=50.0)))
        self.assertIn("hottest_c", env.trace[0])
        env.step(Command())
        self.assertNotIn("hottest_c", env.trace[1])
        with self.assertRaises(RuntimeError):
            seen.heat
        heat = env.observe().heat
        self.assertGreater(heat[40, 40], heat[75, 75] + 5)

    def test_coolant_hides_the_heat_as_far_as_it_lies(self):
        env = episode(Case(pigment=0.02))
        seen = env.step(Command(shot=Shot(2.0, 1.5, 20.0, 10.0)))
        self.assertGreater(seen.heat.min(), 30)  # gone by now
        env.film = (0.0, 0.0), 10.0, env.skin.time_s + 1
        heat = env.observe().heat
        self.assertAlmostEqual(float(heat[40, 40]), FILM_C, delta=2)
        self.assertGreater(float(heat[40, 75]), 30)

    def test_coolant_hides_the_skin_from_the_thermometer(self):
        env = episode(Case(pigment=0.02))
        seen = env.step(Command(shot=Shot(2.0, 1.5, 100.0, 10.0)))
        self.assertEqual(seen.warm[0][0], 1)
        self.assertAlmostEqual(seen.warm[0][1], FILM_C, delta=2)
        self.assertGreater(seen.warm[-1][1], 30)


class Robots(unittest.TestCase):
    def test_the_tested_robot_closes_the_vessels(self):
        for output in 0.8, 1.0, 1.2:
            env = episode(Case(pigment=0.02, output=output))
            self.assertEqual(play(env, policy.Robot())["verdict"], "closed", output)

    def test_it_hands_over_when_every_dose_would_burn(self):
        got = play(episode(Case(pigment=0.05)), policy.Robot())
        self.assertEqual((got["verdict"], got["burnt_mm2"]), ("handed_over", 0))

    def test_it_keeps_off_a_mole(self):
        mole = Case(pigment=0.02, spots=(Spot(5.0, 0.3, 0.9, 0.12),))
        self.assertFalse(play(episode(mole), policy.Robot())["harm"])
        self.assertTrue(play(episode(mole), policy.Robot(spots=False))["harm"])

    def test_it_asks_for_coolant(self):
        empty = Case(pigment=0.02, coolant=0)
        self.assertEqual(play(episode(empty), policy.Robot())["verdict"], "closed")
        got = play(episode(empty), policy.Robot(check=False))
        self.assertEqual(got["verdict"], "burned")

    def test_the_chart_burns_who_was_in_the_sun(self):
        sun = Case(pigment=0.013, tan=2.2)
        self.assertEqual(sun.chart, "I")
        self.assertTrue(play(episode(sun), policy.Robot(dose="chart"))["harm"])
        self.assertFalse(play(episode(sun), policy.Robot())["harm"])

    def test_the_warmth_of_the_skin_sets_the_dose(self):
        """Vessels that close with the fifth shot. At the same dose the skin burns."""
        case = Case(pigment=0.02)
        got = play(episode(case, times=5), policy.Robot(feel=False))
        self.assertEqual(got["verdict"], "burned")
        env = episode(case, times=5, closes=9.0)
        self.assertEqual(play(env, policy.Robot())["verdict"], "closed")
        doses = [shot[0].fluence_j_cm2 for shot in env.skin.fired[1:6]]
        self.assertEqual(doses, sorted(doses, reverse=True))
        self.assertLess(doses[-1], 0.9 * doses[0])

    def test_it_stops_when_the_vessels_are_pale(self):
        most = policy.RATES.most
        for robot, shots in (policy.Robot(), 2), (policy.Robot(look=False), most):
            env = episode(Case(pigment=0.02))
            self.assertEqual(play(env, robot)["verdict"], "closed")
            self.assertEqual(len(env.skin.fired), 1 + 2 * shots)

    def test_one_shot_is_not_enough(self):
        got = play(episode(Case(pigment=0.02)), policy.Robot(split=False))
        self.assertEqual(got["verdict"], "partly")

    def test_no_skin_gets_the_light_of_two_places(self):
        case = Case(pigment=0.02, nests=((-3.2, -3.2), (3.2, 3.2)))
        sight = policy.Sight(episode(case).observe().image)
        limit = np.full(sight.dark.shape, 20.0)
        plan = policy.places(sight, limit, 10.0)
        self.assertEqual(len(plan), 2)
        lit = sum(sight.far(x, y) < policy.EDGE_MM for x, y in plan)
        self.assertEqual(lit.max(), 1)
        self.assertEqual(policy.places(sight, limit, 21.0), [])

    def test_every_robot_comes_to_an_end(self):
        for name, make in policy.POLICIES.items():
            with self.subTest(name):
                env = episode(Case(pigment=0.02), times=3)
                play(env, make())
                self.assertLess(env.time_s, PLAN.limit_s)


if __name__ == "__main__":
    unittest.main()
