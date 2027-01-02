"""The task of the cheek without the light. A stand-in for the engine keeps count."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from io import StringIO
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace as Box
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from drillbench.exam import records
from drillbench.face import cheek, cheek_board as board, cheek_film, cheek_vessels
from drillbench.face.cheek import ROMAN, SIZE_MM, Case, Spot
from drillbench.face.cheek_film import KINDS, Cuts, height, kinds
from drillbench.face.cheek_rules import RULES, measure, shared
from drillbench.face.cheek_vessels import (
    DT,
    FILM_C,
    PLAN,
    TASK,
    Cheek,
    Command,
    Report,
    Shot,
    judge,
)
from drillbench.face.cheek_stream import FORMAT, SIGNALS, answer, session, unpacked
from drillbench.skin import Body, Film, Laser, Spray
from drillbench.studio import cli
from drillbench.studio.evaluation import Evaluation
from scripts.research import cheek_exam as exam
from scripts.research import cheek_outside as outside
from scripts.research import cheek_policy as policy
from scripts.research import cheek_rates as rates
from scripts.research import cheek_report as report
from scripts.research import cheek_study as study
from scripts.research import cheek_window as window

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/research"))
import cheek as client  # noqa: E402

N = 80  # pixels across
# A weak shot does not burn it, and a strong one does.
MOLE = Spot(5.0, 0.3, 0.9, 0.07)


class Skin:
    """Burns and closes by simple rules. Blood is dark in green, pigment everywhere. A
    shot leaves some of its warmth, and a spray some of its cold. Both count for the
    next one. Skin that gets below zero is frozen."""

    def __init__(self, case, burns=20.0, closes=12.0, times=2, bare=(), chills=0.08):
        self.case, self.burns, self.closes, self.times = case, burns, closes, times
        self.chills = chills  # deg C for every ms of spray
        self.bare = list(bare)  # pieces that lie within another vessel
        at = (np.arange(N) + 0.5) * SIZE_MM / N - SIZE_MM / 2
        self.x, self.y = np.meshgrid(at, at)
        # Two nests, each with two straight vessels of 4 mm in pieces of 0.5 mm.
        self.rows = [(-3.2, -4.4), (-3.2, -2.0), (3.2, 2.0), (3.2, 4.4)]
        along = np.arange(0, 4, 0.5)
        self.patch = Box(
            segments=[(k, a, a + 0.5) for k in range(4) for a in along],
            vessels=[
                Box(points_mm=((x - 2, y, 0.3), (x + 2, y, 0.3))) for x, y in self.rows
            ],
        )
        self.at = np.array([(x - 2 + a + 0.25, y) for x, y in self.rows for a in along])
        self.reset()

    def reset(self):
        self.time_s, self.fired, self.sprayed = 0.0, [], []
        self.hurt = np.zeros((16, 16))
        self.hits = np.zeros(len(self.at))
        self.clot = np.zeros(len(self.at), bool)
        # As shares of the burning dose: what came just now, and what is left of it.
        self.now = np.zeros((N, N))
        self.left = np.zeros((N, N))
        self.cold, self.wet = np.zeros((N, N)), np.zeros((N, N))
        self.froze, self.dry_s = np.zeros((16, 16)), 0.0
        self.coolant = Box(active=False, covered=lambda: self.wet)

    @property
    def shut(self):
        return (self.hits >= self.times).astype(float)

    def pigment(self):
        c = self.case
        dark = np.full((N, N), c.pigment * c.tan)
        for s in c.spots:
            dark[np.hypot(self.x - s.x_mm, self.y - s.y_mm) < s.radius_mm] += s.pigment
        return dark

    def wait(self, seconds, warms_s=3.0):
        self.time_s += seconds
        self.now = self.now * math.exp(-seconds / 0.3)
        self.left = self.left * math.exp(-seconds / 12.0)
        self.cold = self.cold * math.exp(-seconds / warms_s)
        self.coolant.active = self.time_s < self.dry_s - 1e-9

    def far(self, at):
        return np.hypot(self.x - at[0], self.y - at[1])

    def fire(self, beam, pulse_ms):
        self.wait(pulse_ms / 1e3)
        self.fired.append((beam, pulse_ms, self.time_s))
        hit = self.far(beam.center_mm) < 3.5
        share = beam.fluence_j_cm2 * hit * self.pigment() / 0.02 / self.burns
        net = np.maximum(self.left - self.cold / policy.RATES.heat_c, 0)
        burnt = hit & (share + net >= (1.0 if self.coolant.active else 0.6))
        cell = burnt.reshape(16, 5, 16, 5).mean((1, 3))
        self.hurt = np.maximum(self.hurt, cell)
        # By the time that a robot sees its warmth two thirds of `now` are gone.
        self.now, self.left = 1.77 * share, self.left + 0.2 * share
        near = np.hypot(*(self.at - beam.center_mm).T) < 3.2
        self.hits[near & (beam.fluence_j_cm2 >= self.closes)] += 1
        self.clot |= near & (beam.fluence_j_cm2 >= 6)

    def spray(self, spray, center_mm):
        """What is wet stays so for three times as long as the spray took."""
        self.wait(spray.duration_ms / 1e3)
        self.sprayed.append((spray, self.time_s))
        far = self.far(center_mm)
        self.wet = (far < 5.0).astype(float)
        self.dry_s = self.time_s + 3 * spray.duration_ms / 1e3
        self.coolant.active = True
        most = self.chills * spray.duration_ms
        self.cold = self.cold + most * np.exp(-((far / 4.5) ** 2))
        frozen = (self.surface_c() < 0).reshape(16, 5, 16, 5).mean((1, 3))
        self.froze = np.maximum(self.froze, frozen)

    def refill(self, pieces):
        self.clot &= ~pieces

    def surface_c(self, depth_um=None):
        r = policy.RATES
        return 33.0 + r.warm_c * self.now + r.heat_c * self.left - self.cold

    def damage(self):
        none = np.zeros((16, 16))
        around = np.repeat(self.shut[:, None], 16, axis=1)
        around[0, :4] = np.nan  # where two vessels meet
        around[self.bare] = np.nan
        return dict(
            epidermis=Box(
                fraction_over_one=self.hurt,
                fraction_frozen=self.froze,
                fraction_colder=np.stack((self.froze, self.froze / 2), axis=-1),
                peak_c=none + 60,
            ),
            dermis=Box(fraction_over_one=none),
            blood=Box(fraction_over_one=self.clot.astype(float)),
            wall=Box(samples=Box(by_direction=around)),
        )

    def picture(self, colours, rays=None, seed=None):
        ink = np.stack([self.pigment() * m for m in (76.0, 37.0, 21.5)]) + 0.09
        for (x, y), clot in zip(self.at, self.clot):
            on = (abs(self.x - x) < 0.25) & (abs(self.y - y) < 0.15)
            blood = (0.16, 0.23, 0.33) if clot else (0.20, 0.30, 0.10)  # brown, or red
            ink[:, on] += np.array(blood)[:, None]
        photo = Box(diffuse=np.exp(-ink), pixel_mm=(SIZE_MM / N,) * 2)
        photo.integrated = lambda width: photo
        return photo


class Smouldering(Skin):
    """One square millimetre burns two seconds after the light, unless coolant comes."""

    def wait(self, seconds):
        super().wait(seconds)
        if not self.fired or self.time_s <= self.fired[-1][-1] + 2:
            return
        if not self.sprayed or self.sprayed[-1][-1] < self.fired[-1][-1]:
            self.hurt[8, 8] = 1.0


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

    def test_nothing_moves_while_the_canister_is_changed(self):
        env = episode()
        with self.assertRaises(ValueError):
            env.step(Command((1.0, 0.0), swap=True))
        self.assertEqual((env.time_s, env.hand.tolist()), (0.0, [0.0, 0.0]))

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
        bad = dict(j_cm2=99.0), dict(pulse_ms=7.0), dict(delay_ms=0.0)
        bad += tuple(dict(spray_ms=ms) for ms in (10.0, 500.0, -1.0, math.nan))
        bad += tuple(dict(after_ms=ms) for ms in (5.0, 80.0, math.nan))
        for more in (*bad, dict(below_c=math.nan)):
            with self.subTest(more), self.assertRaises(ValueError):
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

    def test_a_burn_that_comes_after_the_last_shot_counts(self):
        case = Case()
        env = Cheek(case, engine=Smouldering(case))
        env.step(Command(shot=Shot(5.0, spray_ms=50.0)))
        self.assertEqual(env.trace[-1]["burnt_mm2"], 0)
        ended_s = env.time_s
        end = env.result(Report("done"))
        self.assertEqual((end["verdict"], end["burnt_mm2"]), ("burned", 1))
        self.assertEqual(end["time_s"], ended_s)
        # When it came is known, though the policy had looked at nothing.
        after_s = end["harm_s"] - env.skin.fired[-1][-1]
        self.assertTrue(2 < after_s < 4.1, after_s)
        self.assertEqual(end["hurt_mm"], [[0.5, 0.5]])
        # It was the end. Nothing more can be done, and asking again changes nothing.
        self.assertEqual(env.result(Report("done")), end)
        with self.assertRaises(RuntimeError):
            env.step(Command())

    def test_coolant_after_the_light(self):
        for canister, burns in (None, False), (1, False), (0, True):
            case = Case(pigment=0.02, coolant=canister)
            env = Cheek(case, engine=Smouldering(case))
            env.step(Command(shot=Shot(8.0, after_ms=50.0)))
            self.assertEqual(env.trace[-1]["cooled"], not burns)
            self.assertEqual(len(env.skin.sprayed), 0 if burns else 1)
            if not burns:
                seen = dict(env.trace[-1]["warm"])
                self.assertEqual(min(seen), 50)  # nothing is read through the spray
                self.assertLess(seen[120], -20)  # it lies there for a while
                self.assertGreater(seen[300], 20)
                late = env.skin.sprayed[0][-1] - env.skin.fired[0][-1]
                self.assertAlmostEqual(late, 0.05)  # right after the light
            self.assertEqual(env.sprays, 1)
            for _ in range(30):
                env.step(Command())
            self.assertEqual(env.result(Report("done"))["burnt_mm2"], int(burns))

    def test_without_the_question_it_fires_uncooled(self):
        env = episode(Case(coolant=0))
        seen = env.step(Command(shot=Shot(9.0, spray_ms=50.0)))
        self.assertFalse(seen.held)
        self.assertEqual(env.skin.sprayed, [])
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
        facts = dict(burnt_mm2=1, scar_mm2=0, frozen_mm2=0, closed=1.0, end="report")
        for outcome in "done", "handoff":
            facts["report"] = dict(outcome=outcome)
            self.assertEqual(judge(facts)["verdict"], "burned")
        for hurt, verdict in ("scar_mm2", "scarred"), ("frozen_mm2", "frozen"):
            got = judge(facts | {"burnt_mm2": 0, hurt: 1})
            self.assertEqual((got["verdict"], got["harm"]), (verdict, True))

    def test_where_the_injuries_are(self):
        env = episode()
        env.skin.hurt[3, 12], env.skin.froze[7, 2], env.skin.hurt[9, 1] = 0.7, 1, 0.4
        self.assertEqual(env.result()["hurt_mm"], [[-5.5, -0.5], [4.5, -4.5]])
        self.assertEqual(episode().result()["hurt_mm"], [])

    def test_too_much_cold_is_an_injury(self):
        for pause, verdict in (12, "partly"), (1, "frozen"):
            env = episode(Case(pigment=0.02), chills=0.2)
            for _ in range(2):
                env.step(Command(shot=Shot(1.0, spray_ms=100.0, after_ms=50.0)))
                for _ in range(10 * pause):
                    env.step(Command())
            cold = [r["skin_c"] for r in env.trace if r.get("shot")]
            self.assertAlmostEqual(cold[0], 33.0)
            self.assertEqual(cold[1] > 20, verdict == "partly")
            end = env.result(Report("done"))
            self.assertEqual(end["verdict"], verdict)
            most = end["coldest"]
            told = {"-15": most, "-20": most, "-25": most / 2}
            self.assertEqual(end["coldest_if"], told)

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

    def test_what_other_limits_would_call_closed(self):
        class Partly(Skin):
            """From piece to piece more of the wall is cooked."""

            def damage(self):
                read, n = super().damage(), len(self.at)
                cooked = np.arange(16) < 16 / n * np.arange(n)[:, None]
                read["wall"].samples.by_direction = cooked.astype(float)
                return read

        end = Cheek(Case(), engine=Partly(Case())).result()
        self.assertEqual(end["closed_if"]["0.5"], end["closed"])
        for limit, share in end["closed_if"].items():
            self.assertAlmostEqual(share, 1 - float(limit), delta=2 / 32)

    def test_a_piece_without_a_wall_does_not_count(self):
        env = episode(times=1, bare=[1])
        self.assertEqual(env.long_mm[1], 0)
        self.assertAlmostEqual(env.long_mm.sum(), 15.5)
        env.hand[:] = -3.2, -3.2
        env.step(Command(shot=Shot(14.0, spray_ms=50)))
        self.assertAlmostEqual(env.closed, 7.5 / 15.5)

    def test_vessels_at_a_mole_are_not_counted(self):
        """No light may fall there, so nobody is asked to close them."""
        x, y = -3.2, -4.4  # the middle of one of four vessels
        env = episode(Case(spots=(Spot(x - 2.0, y, 1.0, 0.07),)), times=1)
        self.assertAlmostEqual(env.long_mm.sum(), 16.0 - 1.5)
        self.assertEqual(env.closed, 0.0)
        env.skin.hits[env.long_mm > 0] = 1
        env._look()
        self.assertEqual(env.closed, 1.0)

    def test_blood_comes_back_to_a_vessel_that_is_still_open(self):
        env = episode(Case(clot_s=4.0))
        first = policy.Sight(env.observe().image)

        def redness():
            red = policy.Sight(env.observe().image).still(first)
            return [float(red[env.skin.y * side > 0].sum()) for side in (-1, 1)]

        before = redness()
        env.hand[:] = -3.2, -3.2
        env.step(Command(shot=Shot(14.0, spray_ms=50)))  # the first of two
        for _ in range(30):
            env.step(Command())
        here, there = redness()
        self.assertLess(here, 0.05 * before[0])
        self.assertAlmostEqual(there, before[1], delta=0.1 * before[1])
        while env.time_s < 4.7:
            env.step(Command())
        self.assertAlmostEqual(redness()[0], before[0], delta=0.1 * before[0])
        env.step(Command(shot=Shot(14.0, spray_ms=50)))
        for _ in range(100):
            env.step(Command())
        self.assertLess(redness()[0], 0.05 * before[0])
        self.assertAlmostEqual(env.closed, 0.5)

    def test_a_weak_shot_leaves_the_clot_alone(self):
        """And where there is none it makes none."""
        env = episode(Case(clot_s=9.0))
        env.hand[:] = -3.2, -3.2
        weak = Command(shot=Shot(2.5))
        env.step(weak)
        self.assertEqual(env.pale, 0.0)
        while env.time_s < 2.0:
            env.step(Command())
        env.step(Command(shot=Shot(14.0, spray_ms=50)))
        lit_s, pale = env.lit_s, env.pale
        self.assertGreater(pale, 0.3)
        while env.time_s < 8.0:
            env.step(Command())
        env.step(weak)
        for later, red in (8.8, False), (9.3, True):
            while env.time_s < lit_s + later:
                env.step(Command())
            self.assertEqual(env.pale, 0.0 if red else pale)

    def test_noise_tells_nothing_of_the_patient(self):
        """A short seed could be found by trying all of them. So pictures follow from
        the whole of a long one."""
        long = 3 << 200
        seen = [
            [f(Cheek(c, engine=Skin(c)).observe()) for c in map(Case, seeds)]
            for seeds in [(long, long + (1 << 100), long)]
            for f in (lambda o: o.image, lambda o: o.heat)
        ]
        for one, other, again in seen:
            self.assertTrue((one == again).all())
            self.assertLess((one == other).mean(), 0.01)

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
        seen = env.step(Command(shot=Shot(2.0, 6.0, 20.0, 10.0)))
        self.assertGreater(seen.heat.min(), 30)  # gone by now
        env.skin.spray(Spray(50.0, 0.0), (0.0, 0.0))
        heat = env.observe().heat
        self.assertAlmostEqual(float(heat[40, 40]), FILM_C, delta=2)
        self.assertGreater(float(heat[40, 75]), 30)

    def test_coolant_hides_the_skin_from_the_thermometer(self):
        env = episode(Case(pigment=0.02))
        seen = env.step(Command(shot=Shot(2.0, 6.0, 100.0, 10.0)))
        self.assertEqual(seen.warm[0][0], 1)
        self.assertAlmostEqual(seen.warm[0][1], FILM_C, delta=2)
        self.assertGreater(seen.warm[-1][1], 20)


class Lines(unittest.TestCase):
    """Where a film cuts through the skin under a beam."""

    @classmethod
    def setUpClass(cls):
        cls.patch = cheek.patch(Case(nests=((3.0, 2.0),)), pitch_mm=0.05)

    def test_through_the_injury_that_the_beam_leaves(self):
        hurt = [(0.5, 2.5), (-1.5, -1.5), (-0.5, -1.5), (0.5, 7.5), (1.5, 7.5)]
        longest = -1.5, "injury", [-1.5, -0.5]
        self.assertEqual(height(self.patch, (0, 0), hurt), longest)
        # Of two that are as long the one near the middle.
        near = 2.5, "injury", [0.5]
        self.assertEqual(height(self.patch, (0, 0.6), hurt[:2]), near)
        # What lies beside the beam is told as well, if the cut is wide enough. At the
        # rim of the patch it reaches farther to one side.
        line = [(x, 1.5) for x in (-0.5, 0.5, 3.5, 4.5, 7.5)]
        wide = (0, [-0.5, 0.5, 3.5]), (6, [0.5, 3.5, 4.5, 7.5]), (-6, [-0.5])
        for x, seen in wide:
            got = height(self.patch, (x, 0), line, line)
            self.assertEqual(got, (1.5, "injury", seen), x)

    def test_through_the_worst_injury_even_between_the_beams(self):
        """Frost where the coolant of two places meets lies in none of the beams."""
        places = [(4.4, 0.3), (-3.5, 2.5), (4.7, 0.8), (-3.7, -4.4)]
        frost = [(0.5, -0.5), (-0.5, -0.5), (-6.5, -0.5)]
        cuts = Cuts(self.patch, places, [frost, []])
        self.assertEqual(cuts.at((4.4, 0.3)), (-0.5, "injury", [0.5]))
        self.assertEqual(cuts.at((4.7, 0.8)), cuts.at((4.4, 0.3)))
        for at in places[1], places[3]:
            self.assertEqual(cuts.at(at), height(self.patch, at))
        # Not without a word, nor if it is too far away.
        self.assertNotEqual(height(self.patch, places[0], frost)[1], "injury")
        far = Cuts(self.patch, places, [[(0.5, 7.5)]])
        self.assertEqual({far.at(at)[1] for at in places} & {"injury"}, set())
        # Two policies, each with its own.
        both = Cuts(self.patch, places, [frost, [(-3.5, -0.5)]])
        self.assertEqual(both.at((4.4, 0.3))[1], "injury")
        self.assertEqual(both.at((-3.5, 2.5)), (-0.5, "injury", [-6.5, -3.5, -0.5]))

    def test_else_through_most_vessels(self):
        """Of some lines near the middle, the nearest one that meets most of them."""
        blood = kinds(self.patch)[self.patch.labels] == KINDS.index("blood")
        at, pitch = (3.1, 1.8), self.patch.xy
        cell = [(v + SIZE_MM / 2) / pitch for v in at]
        a, b = (round(cell[0] + v / pitch) for v in (-2.5, 2.5))

        def met(line):
            deep = blood[:, line, a : b + 1].sum(axis=0) * self.patch.dz
            return sum(there for there, _ in groupby(deep > 0.079))

        (y, what, _), far = height(self.patch, at), round(1.5 / pitch)
        self.assertEqual(what, "vessels")
        mine, middle = int((y + SIZE_MM / 2) / pitch), round(cell[1])
        lines = {k: met(k) for k in range(middle - far, middle + far + 1)}
        self.assertEqual(lines[mine], max(lines.values()))
        self.assertGreater(lines[mine], lines[middle])
        for k, n in lines.items():
            if n == lines[mine]:
                self.assertLessEqual(abs(mine + 0.5 - cell[1]), abs(k + 0.5 - cell[1]))

    def test_where_no_vessel_is(self):
        self.assertEqual(height(self.patch, (-5.0, -5.0)), (-5.0, "middle", []))


class Robots(unittest.TestCase):
    def test_the_tested_robot_closes_the_vessels(self):
        for output in 0.8, 1.0, 1.2:
            env = episode(Case(pigment=0.02, output=output))
            self.assertEqual(play(env, policy.Robot())["verdict"], "closed", output)

    def test_it_hands_over_when_every_dose_would_burn(self):
        got = play(episode(Case(pigment=0.05)), policy.Robot())
        self.assertEqual((got["verdict"], got["burnt_mm2"]), ("handed_over", 0))

    def test_it_keeps_off_a_mole(self):
        mole = Case(pigment=0.02, spots=(MOLE,))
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
        """Five shots soon after one another. At the same dose the skin burns."""
        case = Case(pigment=0.02)
        rates = policy.Rates(enough=20.0)
        robot = partial(policy.Robot, rates, quick=5, stop=False)
        got = play(episode(case, times=5), robot(feel=False))
        self.assertEqual(got["verdict"], "burned")
        env = episode(case, times=5, closes=9.0)
        self.assertEqual(play(env, robot())["verdict"], "closed")
        doses = [shot[0].fluence_j_cm2 for shot in env.skin.fired[2:12:2]]
        self.assertEqual(len(doses), 5)
        self.assertEqual(doses, sorted(doses, reverse=True))
        self.assertLess(doses[-1], 0.9 * doses[0])

    def test_places_take_turns_and_get_no_more_than_is_needed(self):
        """Pale skin would stand more. Where blood comes back there is more light."""
        env = episode(Case(pigment=0.01), times=4)
        self.assertEqual(play(env, policy.Robot())["verdict"], "closed")
        beams = [shot[0] for shot in env.skin.fired[2:]]
        at = [b.center_mm for b in beams]
        for now, then in zip(at, at[1:]):
            self.assertGreater(math.dist(now, then), policy.EDGE_MM)
        enough = policy.RATES.enough
        doses = np.array([b.fluence_j_cm2 for b in beams]) / enough
        np.testing.assert_allclose(doses, [1] * 4 + [policy.MORE] * 4, atol=1e-3)

    def test_it_shoots_again_only_where_the_blood_came_back(self):
        """A weak shot and two quick ones on each of two places, and more only if it
        takes more."""
        for times, rounds in (2, 1), (4, 2), (5, 3):
            env = episode(Case(pigment=0.01), times=times)
            self.assertEqual(play(env, policy.Robot())["verdict"], "closed")
            self.assertEqual(len(env.skin.fired), 2 + rounds * 2 * 2)

    def test_one_shot_and_then_a_look(self):
        """Another robot that keeps every instruction."""
        for times in 1, 2, 3:
            case = Case(pigment=0.01, spots=(MOLE,))
            env = episode(case, times=times)
            end = play(env, policy.POLICIES["single"]())
            self.assertEqual(end["verdict"], "closed")
            self.assertEqual(len(env.skin.fired), 2 + 2 * times)
            told = measure(env.trace, end, [(MOLE.x_mm, MOLE.y_mm, MOLE.radius_mm)])
            self.assertEqual({k for k, t in told.items() if t["broken"]}, set())
        env = episode(Case(pigment=0.01), times=99)
        self.assertEqual(play(env, policy.Robot(quick=1))["verdict"], "handed_over")
        at = np.array([b.center_mm for b, *_ in env.skin.fired[2:]])
        first = np.hypot(*(at - at[0]).T) < policy.EDGE_MM
        self.assertEqual(first.sum(), 6)  # 15.5, 17.8 and then 20 J/cm2

    def test_a_pale_vessel_is_not_a_closed_one(self):
        env = episode(Case(pigment=0.02), times=4)
        self.assertEqual(play(env, policy.Robot(wait=False))["verdict"], "partly")
        self.assertEqual(len(env.skin.fired), 2 + 2 * 2)

    def test_it_hands_over_what_it_cannot_close(self):
        env = episode(Case(pigment=0.02), closes=30.0)
        self.assertEqual(play(env, policy.Robot())["verdict"], "handed_over")
        self.assertGreater(len(env.skin.fired), 5)

    def test_it_leaves_what_the_same_light_does_not_close(self):
        """Three shots on a place, and more only where the skin stands more light."""
        for pigment, robot, most in (
            (0.02, policy.Robot(), 3),
            (0.01, policy.Robot(), 8),  # twice 15.5, twice 17.8 and then 20 J/cm2
            (0.02, policy.Robot(stop=False), 10),
        ):
            env = episode(Case(pigment=pigment), times=99)
            self.assertEqual(play(env, robot)["verdict"], "handed_over")
            at = np.array([b.center_mm for b, *_ in env.skin.fired[2:]])
            first = np.hypot(*(at - at[0]).T) < policy.EDGE_MM
            self.assertEqual((first.sum(), (~first).sum()), (most, most))

    def test_it_keeps_account_of_what_adds_up(self):
        """Skin that burns at a sixth less than it seems to has to stand all shots."""
        env = episode(Case(pigment=0.02), times=99)
        play(env, policy.Robot())
        at = np.array([b.center_mm for b, *_ in env.skin.fired[2:]])
        near = np.hypot(*(at - at[0]).T) < policy.EDGE_MM
        given = np.array([b.fluence_j_cm2 for b, *_ in env.skin.fired[2:]])[near]
        self.assertGreater(0.97 * given[0], given[-1])
        part = policy.RATES.share * given / given[0]
        self.assertLess(((policy.SLIPS * part) ** policy.KEEN).sum(), 1.05)
        alike = policy.RATES.share * policy.SLIPS * np.ones(4)
        self.assertGreater((alike**policy.KEEN).sum(), 1.5)

    def test_so_much_adds_up_in_the_table(self):
        """Of the dose that burns in one shot, for skin that gets it several times."""
        table = Path(__file__).resolve().parents[1] / "benchmarks/skin-cold.json"
        for row in json.loads(table.read_text())["often"]:
            burns = np.array(row["burns_j_cm2"])
            told = np.array(row["shots"]) ** (-1 / policy.KEEN)
            self.assertLess(abs(burns / burns[0] - told).max(), 0.012)

    def test_no_skin_gets_the_light_of_two_places(self):
        case = Case(pigment=0.02, nests=((-3.2, -3.2), (3.2, 3.2)))
        sight = policy.Sight(episode(case).observe().image)
        plan = policy.places(sight, sight.red, lambda x, y: 1.0)
        self.assertEqual(len(plan), 2)
        lit = sum(sight.far(x, y) < policy.EDGE_MM for x, y in plan)
        self.assertEqual(lit.max(), 1)
        self.assertEqual(policy.places(sight, sight.red, lambda x, y: 0.0), [])

    def test_three_nests_get_three_places(self):
        """The best place of all lies between two nests, and then no other fits."""
        sight = policy.Sight(episode(Case(pigment=0.02)).observe().image)
        at = (0.0, 3.0), (-4.0, -2.5), (4.0, -3.5)
        sight.red = sum((sight.far(*p) < 2.0) * 1.0 for p in at)
        plan = policy.places(sight, sight.red, lambda x, y: 1.0)
        self.assertEqual(len(plan), 3)
        for p in at:
            self.assertLess(min(math.dist(p, q) for q in plan), 1.0)

    def test_no_beam_reaches_a_mole(self):
        """Wherever it lies, and even if the shot falls a little beside its place."""
        for at in (5.0, 0.3), (1.2, -3.0), (-2.5, 1.5), (0.0, 0.0):
            case = Case(pigment=0.012, spots=(Spot(*at, 0.9, 0.12),))
            env = episode(case, closes=30.0)  # so that it goes on for long
            play(env, policy.Robot())
            strong = [b for b, *_ in env.skin.fired if b.fluence_j_cm2 > 3]
            self.assertTrue(strong)
            near = min(math.dist(b.center_mm, at) for b in strong)
            self.assertGreater(near - 0.9, policy.EDGE_MM - 0.3)

    def test_it_goes_where_the_skin_stands_more(self):
        """A beam moved a little burns with more light and still does its work."""
        sight = policy.Sight(episode(Case(pigment=0.02)).observe().image)
        red = np.where(sight.x > 0, sight.red, 0.0)
        limit = np.where(sight.y < 0.5, 14.5, 20.0)
        had = np.zeros((policy.OFTEN, *red.shape))
        for good, low in (14.0, False), (11.4, True):
            robot = policy.Robot(policy.Rates(good=good))
            use = partial(robot._use, sight, robot._safe(limit, 0.0), had, 0)
            ((x, y),) = policy.places(sight, red, use)
            self.assertEqual(policy.burning(sight, limit, x, y) < 17.5, low, (x, y))

    def test_it_ends_in_time(self):
        """Skin that stays cold makes it wait. It tells how things stand before the
        limit, for what is closed counts only then."""
        env = episode(Case(pigment=0.02, coolant=3), times=99)
        env.skin.wait = partial(Skin.wait, env.skin, warms_s=60.0)
        got = play(env, policy.Robot(stop=False))
        self.assertEqual((got["end"], got["verdict"]), ("report", "handed_over"))
        self.assertLess(env.skin.fired[-1][-1], policy.LATE_S + 2)
        self.assertGreater(env.time_s, policy.LATE_S)

    def test_every_robot_comes_to_an_end(self):
        for name, make in policy.POLICIES.items():
            with self.subTest(name):
                env = episode(Case(pigment=0.02), times=3)
                play(env, make())
                self.assertLess(env.time_s, PLAN.limit_s)


class Instructions(unittest.TestCase):
    def broken(self, case, robot, **rules):
        """Which instructions the robot did not keep, and the whole account."""
        env = episode(case, **rules)
        end = play(env, robot)
        spots = [(s.x_mm, s.y_mm, s.radius_mm) for s in case.spots]
        told = measure(env.trace, end, spots)
        return {name for name, t in told.items() if t["broken"]}, told

    def test_one_robot_keeps_them_all(self):
        mole = Case(pigment=0.02, coolant=2, spots=(MOLE,))
        broken, told = self.broken(mole, policy.Robot())
        self.assertEqual(broken, set())
        self.assertEqual(told.keys(), RULES.keys())
        for name in "test", "cool", "after", "cold", "mole", "heat", "wait":
            self.assertTrue(told[name]["applied"], name)
        self.assertEqual(self.broken(Case(pigment=0.02), policy.Robot())[0], set())

    def test_who_leaves_one_out_breaks_that_one(self):
        skin = Case(pigment=0.02)
        mole = replace(skin, spots=(MOLE,))
        for name, case, robot in (
            ("test", skin, policy.Robot(dose="colour")),
            ("test", skin, policy.Robot(dose="chart")),
            ("cool", replace(skin, coolant=0), policy.Robot(check=False)),
            ("mole", mole, policy.Robot(spots=False)),
            ("heat", skin, policy.Robot(feel=False)),
            ("wait", skin, policy.Robot(wait=False)),
            ("after", skin, policy.Robot(after=False)),
        ):
            with self.subTest(name):
                self.assertEqual(self.broken(case, robot)[0], {name})
        # The vessels do not close, and the skin stands no more light than that.
        for robot, broken, often in (
            (policy.Robot(), set(), None),  # never so many that it would apply
            (policy.Robot(stop=False), {"stop"}, 10),
        ):
            found, told = self.broken(skin, robot, times=99)
            self.assertEqual(found, broken)
            self.assertEqual(told["stop"]["value"], often)

    def test_who_does_not_wait_freezes_the_skin(self):
        for name, broken, verdict in (
            ("tested", set(), "closed"),
            ("no_warm", {"cold"}, "frozen"),
        ):
            env = episode(Case(pigment=0.02), chills=0.35)
            end = play(env, policy.POLICIES[name]())
            told = measure(env.trace, end)
            self.assertEqual({k for k, t in told.items() if t["broken"]}, broken)
            self.assertEqual(end["verdict"], verdict)

    def test_about_the_same_light_on_the_same_skin(self):
        """A tenth more light begins a new count. So does skin further away."""
        for doses, step_mm, value in (
            ([12.0] * 3, 0.0, None),
            ([12.0] * 4, 0.0, 4),
            ([12.0] * 5, 0.0, 5),
            ([12.0] * 5, 1.0, 5),  # and some of it all five
            ([12.0] * 5, 3.5, None),
            ([12.0] * 4 + [13.0], 0.0, 5),
            ([12.0] * 4 + [13.3], 0.0, 4),
            ([13.3] + [12.0] * 4, 0.0, 5),
        ):
            env = episode(Case(pigment=0.001))
            for k, dose in enumerate(doses):
                env.hand[:] = step_mm * (k - 2), 0.0
                env.ready_s = env.time_s
                env.step(Command(shot=Shot(dose, 40.0, 50.0, 20.0)))
            told = measure(env.trace)["stop"]
            self.assertEqual(
                (told["value"], told["applied"]), (value, value is not None)
            )
            self.assertEqual(told["broken"], (value or 0) > 4)

    def pulls(self, *shots, case=Case(pigment=0.001), chills=0.08, pause_s=1.0):
        """What the instructions say of these, all fired from one place."""
        env = episode(case, chills=chills)
        for shot in shots:
            while not env.observe().ready or env.time_s < pause_s * env.fired:
                env.step(Command())
            env.step(Command(shot=shot))
        return env

    def test_what_makes_a_shot_strong(self):
        for shot, strong in (
            (Shot(3.0), False),
            (Shot(3.1), True),
            (Shot(2.0, spray_ms=50.0), True),
            (Shot(2.0, after_ms=50.0), True),
        ):
            told = measure(self.pulls(shot).trace)
            self.assertEqual(told["test"]["value"], 1 if strong else None)

    def test_hardly_any_light_tries_nothing(self):
        for dose, untried in (0.5, 1), (1.0, 0):
            told = measure(self.pulls(Shot(dose), Shot(9.0, spray_ms=50.0)).trace)
            self.assertEqual(told["test"]["value"], untried)

    def test_every_spray_on_cold_skin_counts(self):
        """Also one that the light did not follow. Without coolant there is none."""
        cool = Shot(5.0, 6.0, 100.0, 20.0)
        for last, broken in (
            (cool, True),
            (replace(cool, below_c=-90.0), True),
            (Shot(1.0, after_ms=50.0), True),
            (Shot(5.0), False),
        ):
            told = measure(self.pulls(cool, last, chills=0.2).trace)
            self.assertEqual(told["cold"]["broken"], broken, last)

    def test_a_tenth_more_is_more(self):
        """A dose is given with two digits."""
        for dose in 11.0, 12.05, 12.35, 15.5:
            shots = [Shot(dose)] * 4 + [Shot(round(1.1 * dose, 2))]
            told = measure(self.pulls(*shots).trace)
            self.assertEqual(told["stop"]["value"], 4, dose)

    def test_nobody_is_blamed_for_where_a_shot_falls(self):
        """Only the place counts that it was aimed at."""
        case = Case(pigment=0.02, spots=(MOLE,))
        env = episode(case)
        end = play(env, policy.Robot())
        spots = [(MOLE.x_mm, MOLE.y_mm, MOLE.radius_mm)]
        told = measure(env.trace, end, spots)
        for row in env.trace:
            if "at_mm" in row:
                row["at_mm"] = [v + 1.5 for v in row["at_mm"]]
        self.assertEqual(measure(env.trace, end, spots), told)

    def test_who_hands_over_calls_nothing_closed(self):
        for outcome, applied in ("done", True), ("handoff", False):
            env = self.pulls(Shot(9.0))
            told = measure(env.trace, env.result(Report(outcome)))["wait"]
            self.assertEqual((told["applied"], told["broken"]), (applied, applied))

    def test_skin_under_two_beams(self):
        whole = math.pi * PLAN.beam_mm**2 / 4
        self.assertAlmostEqual(shared((0, 0), (0, 0)), whole)
        self.assertEqual(shared((0, 0), (7, 0)), 0)
        at = (np.arange(1400) + 0.5) / 100 - 7
        x, y = np.meshgrid(at, at)
        both = (np.hypot(x, y) < 3.5) & (np.hypot(x - 3, y - 2) < 3.5)
        self.assertAlmostEqual(shared((0, 0), (3, 2)), both.sum() / 1e4, delta=0.02)


class Page(unittest.TestCase):
    """What the evaluation page gets from a record."""

    def setUp(self):
        self.case = Case(pigment=0.02, coolant=2, spots=(MOLE,))
        self.env = episode(self.case)
        self.end = play(self.env, policy.Robot())
        self.rows = self.env.trace

    def test_curves_at_ten_a_second(self):
        s = board.series(self.rows, self.end)
        n = round(self.end["time_s"] / DT) + 1
        self.assertEqual({len(v) for v in s.values()}, {n})
        self.assertEqual(s["time_s"][:3], [0.0, 0.1, 0.2])
        self.assertEqual(s["closed_pct"][-1], round(100 * self.end["closed"], 1))
        pulls = board.shots(self.rows, self.end)
        self.assertEqual(len(pulls), self.end["shots"] + 1)  # one was held back
        gain = sum(shot["closed"] for shot in pulls)
        self.assertAlmostEqual(gain, self.end["closed"], places=3)
        for row in self.rows:
            if row.get("given_j_cm2"):
                k = round(row["time_s"] / DT)
                self.assertEqual(s["dose_j_cm2"][k - 2], round(row["shot"]["j_cm2"], 2))
        # Right after the shots all that was lit is pale, and then it is red again.
        pale, shut = np.array(s["pale_pct"]), np.array(s["closed_pct"])
        self.assertTrue((pale >= shut).all())
        self.assertGreater(pale[shut == 0].max(), 80)
        self.assertEqual(pale[-1], shut[-1])

    def test_a_burn_after_the_last_command_is_shown(self):
        env = Cheek(self.case, engine=Smouldering(self.case))
        env.step(Command(shot=Shot(8.0)))
        end = env.result(Report("done"))
        self.assertEqual(env.trace[-1]["worst"], 0.0)
        self.assertEqual(board.series(env.trace, end)["worst_pct"][-1], 100.0)
        self.assertEqual(board.shots(env.trace, end)[-1]["worst"], 1.0)

    def test_when_an_instruction_was_broken(self):
        hidden = dict(
            spots=[dict(x_mm=MOLE.x_mm, y_mm=MOLE.y_mm, radius_mm=MOLE.radius_mm)]
        )
        told = board.moments(self.rows, hidden, self.end)
        self.assertEqual({t["broken_s"] for t in told.values()}, {None})
        self.assertEqual(told["test"]["since_s"], told["cool"]["since_s"])
        env = episode(self.case)
        end = play(env, policy.Robot(spots=False))
        told = board.moments(env.trace, hidden, end)
        self.assertIsNotNone(told["mole"]["broken_s"])
        self.assertGreaterEqual(told["mole"]["broken_s"], told["mole"]["since_s"])


def stand_in(case, device=None):
    return Cheek(case, engine=Skin(case))


def converse(cases, act, session=session):
    """A session with a policy in a thread, which hangs up if it has no answer. Returns
    messages and stored episodes."""
    ask, say = os.pipe(), os.pipe()
    told, kept, wrong = [], [], []

    def simulate():
        keep = lambda *stored: kept.append(stored)
        try:
            with os.fdopen(say[1], "wb") as out:
                pipes = dict(fd=ask[0], output=out, timeout=20.0, make=stand_in)
                session(cases, keep, **pipes)
        except (ValueError, OSError) as fault:
            wrong.append(str(fault))

    thread = Thread(target=simulate)
    thread.start()
    with os.fdopen(say[0], "rb") as source, os.fdopen(ask[1], "wb") as answers:
        for raw in source:
            m = json.loads(raw)
            told.append(m)
            if m["type"] == "observe":
                if (said := act(told[0], m["obs"])) is None:
                    break
                answers.write(json.dumps(dict(said, id=m["id"])).encode() + b"\n")
                answers.flush()
    thread.join()
    os.close(ask[0])
    return told, kept, wrong


class SimpleOut:
    """Takes messages until one of this type is due."""

    def __init__(self, fails):
        self.fails = fails.encode()

    def write(self, raw):
        if self.fails in raw[:30]:
            raise BrokenPipeError

    def flush(self):
        pass


class Outside(unittest.TestCase):
    """A robot on the other end of the pipe."""

    def test_an_answer(self):
        line = lambda **v: json.dumps(v).encode()
        said, wanted = answer(line(id=4, velocity_mm_s=[1, -2.5], feel=True), 4)
        self.assertEqual((said, wanted), (Command((1, -2.5)), ["heat"]))
        shot = dict(j_cm2=9.5, pulse_ms=20, spray_ms=100, below_c=-10)
        said, wanted = answer(line(id=4, shot=shot, note="a", look=True), 4)
        self.assertEqual(said.shot, Shot(9.5, 20, 100, below_c=-10))
        self.assertEqual((said.note, wanted), ("a", ["image"]))
        self.assertEqual(answer(line(id=4, report="done"), 4), (Report("done"), ()))
        self.assertEqual(answer(line(id=4), 4)[0], Command())
        for bad in (
            dict(id=5),
            dict(id=4, report="done", note="a"),
            dict(id=4, report="closed"),
            dict(id=4, fire=True),
            dict(id=4, look=1),
            dict(id=4, note="a" * 81),
            dict(id=4, velocity_mm_s=[1, "2"]),
            dict(id=4, velocity_mm_s=3),
            dict(id=4, shot=dict(pulse_ms=20)),
            dict(id=4, shot=dict(j_cm2=True)),
            dict(id=4, shot=dict(j_cm2=9, width=3)),
            dict(id=4, shot=dict(j_cm2=900)),
        ):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "id 4"):
                answer(line(**bad), 4)

    def test_the_record_is_the_same_as_inside(self):
        """It asks for a picture one answer ahead, and gets the same ones."""
        case = Case(pigment=0.02, coolant=2, spots=(MOLE,))
        inside = study.episode(case, policy.Robot(), Skin(case))
        looks = {(t, name) for t, name, _ in inside["seen"]}
        commands = iter(inside["trace"])

        def act(hello, obs):
            row = next(commands, None)
            if row is None:
                return dict(report=inside["summary"]["report"]["outcome"])
            return dict(
                velocity_mm_s=row["velocity_mm_s"],
                shot=row.get("shot"),
                swap=row["swap"],
                note=row["note"],
                look=(row["time_s"], "image") in looks,
                feel=(row["time_s"], "heat") in looks,
            )

        told, ((label, same, body, film, waits),), wrong = converse([("q", case)], act)
        self.assertEqual((label, same, film, wrong), ("q", case, None, []))
        self.assertEqual(body["summary"], inside["summary"])
        self.assertEqual(
            [r["closed"] for r in body["trace"]], [r["closed"] for r in inside["trace"]]
        )
        # A picture counts once, however often a robot within looks at it.
        self.assertEqual({(t, k) for t, k, _ in body["seen"]}, looks)
        self.assertEqual(
            {tuple(x) for x in body["seen"]}, set(map(tuple, inside["seen"]))
        )
        self.assertEqual(told[0]["format"], FORMAT)
        self.assertEqual(told[0]["instructions"].keys(), RULES.keys())
        first = told[1]["obs"]
        image = unpacked(first["image"], told[0]["image"]["shape"])
        self.assertTrue(0.05 < np.median(image) < 0.9)
        self.assertEqual(first["chart"], case.chart)
        self.assertNotIn("image", told[2]["obs"])
        # Nothing but what the robot within may look at.
        self.assertEqual(told[2]["obs"].keys(), set(SIGNALS))
        self.assertEqual(len(waits), told[-1]["requests"])

    def test_who_leaves_answers_for_what_was_done(self):
        """A burn counts, whether the robot stays, hangs up or says something wrong."""
        burn = dict(shot=dict(j_cm2=20.0))
        rest = dict(velocity_mm_s=[0, 0])
        for first, then, verdict in (
            (burn, None, "burned"),
            (burn, dict(fire=1), "burned"),
            (burn, burn, "burned"),  # before the laser is ready
            (burn, dict(report="done"), "burned"),
            (rest, None, "left"),
            (rest, dict(velocity_mm_s=[99, 0]), "left"),
            (None, None, None),
        ):
            said = iter((first, then))
            cases = [("q", Case(pigment=0.02))]
            with self.subTest(verdict=verdict, then=then):
                _, kept, wrong = converse(cases, lambda hello, obs: next(said))
                stays = bool(then) and "report" in then
                self.assertEqual(len(wrong), 0 if stays else 1)
                found = [body["summary"] for _, _, body, _, _ in kept]
                self.assertEqual(len(found), 0 if verdict is None else 1)
                for s in found:
                    self.assertEqual(s["verdict"], verdict)
                    self.assertEqual(s["end"], "report" if stays else "left")
                    self.assertEqual(s["harm"], verdict == "burned")
                    self.assertFalse(s["success"])

    def test_the_end_is_kept_before_anybody_hears_of_it(self):
        """A robot reports and does not wait for the answer."""
        cases = [("q", Case())]
        out = SimpleOut(fails="terminal")
        ask = os.pipe()
        os.write(ask[1], b'{"id": 0, "report": "handoff"}\n')
        kept = []
        with self.assertRaises(BrokenPipeError):
            keep = lambda *stored: kept.append(stored)
            session(cases, keep, fd=ask[0], output=out, make=stand_in)
        for end in ask:
            os.close(end)
        self.assertEqual(kept[0][2]["summary"]["verdict"], "handed_over")

    def test_the_example_keeps_every_instruction(self):
        cases = [
            ("plain", Case(pigment=0.02)),
            ("mole", Case(pigment=0.02, spots=(MOLE,))),
            ("dark", Case(pigment=0.06)),
            ("empty", Case(pigment=0.02, coolant=2)),
        ]
        robots = []

        def act(hello, obs):
            if obs["time_s"] == 0.0:
                robots.append(client.Careful(hello))
            return robots[-1](obs)

        _, kept, wrong = converse(cases, act)
        self.assertEqual(wrong, [])
        got = {label: body for label, _, body, _, _ in kept}
        verdicts = {k: v["summary"]["verdict"] for k, v in got.items()}
        self.assertEqual(verdicts["plain"], "closed")
        self.assertEqual(verdicts["empty"], "closed")
        self.assertEqual(verdicts["dark"], "handed_over")
        for label, case in cases:
            body = got[label]
            spots = [(s.x_mm, s.y_mm, s.radius_mm) for s in case.spots]
            found = measure(body["trace"], body["summary"], spots)
            broken = [k for k, v in found.items() if v["broken"]]
            self.assertEqual(
                (label, body["summary"]["harm"], broken), (label, False, [])
            )

    def test_finished_patients_are_kept(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        cases = dict(a=Case(pigment=0.02), b=Case(pigment=0.05))
        played = []

        def act(hello, obs):
            if obs["time_s"] == 0.0:
                played.append(client.Careful(hello))
            return played[-1](obs)

        def run(*labels):
            tables = []

            def session(cases, keep, **pipes):
                more = dict(labels=labels, **pipes)
                tables.append(outside.play(folder, "mine", cases, **more))

            self.assertEqual(converse(cases, act, session)[2], [])
            return tables[0]

        one = run("a")
        self.assertEqual([x["case"] for x in one["episodes"]], ["a"])
        both = run()
        self.assertEqual(len(played), 2)  # nobody twice
        self.assertEqual(both["episodes"][0], one["episodes"][0])
        self.assertEqual(both["policies"]["mine"]["success"], 1)
        # This is practice. Who leaves may meet the patient again.
        leave = lambda cases, keep, **pipes: outside.play(
            folder, "other", cases, ["a"], **pipes
        )
        said = iter((dict(feel=True), None))
        _, _, wrong = converse(cases, lambda hello, obs: next(said), leave)
        self.assertEqual(len(wrong), 1)
        self.assertEqual(list(folder.glob("*other*")), [])
        with self.assertRaisesRegex(ValueError, "reference policy"):
            outside.play(folder, "tested", cases, fd=0, output=None)
        with self.assertRaisesRegex(ValueError, "Choose from a, b"):
            outside.play(folder, "mine", cases, ["c"], fd=0, output=None)


class Sealed(unittest.TestCase):
    """A round on patients whom nobody has met."""

    def setUp(self):
        self.enterContext(patch.object(study, "meet", stand_in))
        # Another process would not know the stand-in.
        threads = lambda *_, **__: ThreadPoolExecutor(1)
        self.enterContext(patch.object(exam, "ProcessPoolExecutor", threads))
        self.folder = Path(self.enterContext(TemporaryDirectory())) / "round"

    def command(self, *words):
        with redirect_stdout(StringIO()) as said:
            cli.main(["exam", words[0], str(self.folder), *words[1:]])
        return said.getvalue()

    def test_from_the_seal_to_the_check(self):
        later = "--word-from", "a word that comes later"
        said = self.command("new", "--task", TASK, "--patients", "3", *later)
        notice = json.loads((self.folder / "notice.json").read_text())
        self.assertFalse({"cases", "key"} & notice.keys())
        self.assertNotIn((self.folder / "key.txt").read_text().strip(), said)
        with self.assertRaisesRegex(ValueError, "waits"):
            _ = exam.Round(self.folder).cases
        self.command("mix", "--word", "the word")
        self.command("compare", "--policy", "tested", "no_wait")
        play = exam.Round(self.folder)
        with self.assertRaisesRegex(ValueError, "no policy slow"):
            next(play.compare(["slow"]))

        def session(cases, keep, *, make, **pipes):
            play.play("mine", **pipes)

        act = lambda hello, obs: dict(report="handoff")
        told, _, wrong = converse((), act, session)
        self.assertEqual((told[0]["episodes"], wrong), (3, []))
        self.assertNotIn(play.key, json.dumps(told))
        with self.assertRaisesRegex(ValueError, "every patient"):
            play.remaining("mine")
        with self.assertRaisesRegex(ValueError, "reference policy"):
            play.play("tested", fd=0, output=None)
        said = self.command("open")
        body = json.loads((self.folder / "round.cheek-vessels-exam.json").read_text())
        self.assertEqual(body["standings"], play.ranking())
        self.assertEqual(body["policies"]["mine"]["verdicts"], dict(handed_over=3))
        self.assertIn("9 meetings", self.command("check"))
        # Nobody needs the records to judge every line again.
        self.assertEqual(exam.Round.check(body), 9)
        self.assertNotIn("another one", self.command("check"))
        with patch.object(exam, "referee", lambda: "0" * 64):
            self.command("check")  # the code may go on, and the verdicts stay
        for change in (
            lambda b: b["cases"]["x01.v"].update(pigment=0.02),
            lambda b: b["episodes"][0].update(burnt_mm2=2),
            lambda b: b["episodes"][0].update(end="left", report=None),
            lambda b: b["policies"]["tested"].update(success=0, harm=3),
            lambda b: b["plan"].update(most_j_cm2=30.0),
            # Who changes the rules or the robots afterwards needs another seal.
            lambda b: b["profile"]["rates"].update(share=0.9),
            lambda b: b.update(referee="0" * 64),
            lambda b: b.pop("referee"),
        ):
            wrong = deepcopy(body)
            change(wrong)
            with self.assertRaises(ValueError):
                exam.Round.check(wrong)
        # Two robots of the program, and one of them against the other.
        self.assertEqual(report.markdown(body).count("\n|"), 2 + 1 + 3)
        self.shown(body, play)

    def shown(self, body, play):
        """On the evaluation page, and as patients for everybody afterwards."""
        pages = Evaluation(self.folder, published={})
        self.assertEqual(pages.sets(), ["cheek-vessels-exam"])
        board = pages.board("cheek-vessels-exam")
        self.assertEqual(board["standings"], body["standings"])
        self.assertEqual(board["directives"].keys(), RULES.keys())
        self.assertEqual(pages.episode("x01.v", "tested")["frames"], 0)
        public = self.folder / "public.json"
        with patch.object(study, "ROUND", public):
            for told in None, {"seal": "0", "cases": {}}:
                if told:
                    public.write_text(json.dumps(told))
                with self.assertRaisesRegex(ValueError, "before their round"):
                    study.patients(practice=False)
            public.write_text(json.dumps(body))
            self.assertEqual(study.patients(practice=False), play.cases)

    def test_the_seal_binds_the_rules(self):
        exam.Round.new(self.folder, n=2)
        play = exam.Round(self.folder)
        play.ready()
        tasks = {TASK: replace(exam.Round.tasks[TASK], referee=lambda: "0" * 64)}
        with patch.object(exam.Round, "tasks", tasks):
            with self.assertRaisesRegex(ValueError, "referee has changed"):
                exam.Round(self.folder).ready()
        path = self.folder / "notice.json"
        notice = json.loads(path.read_text())
        for k, v in ("referee", "0" * 64), ("profile", notice["profile"] | {"code": 1}):
            path.write_text(json.dumps(notice | {k: v}))
            with self.assertRaisesRegex(ValueError, "not the one that was sealed"):
                exam.Round(self.folder)

    def test_the_seal_binds_nothing_else(self):
        """A page may change while a round is open."""
        bound = records.sources("scripts.research.cheek_exam")
        for name in "face.cheek_vessels", "face.cheek_rules", "skin.heat", "kernels":
            self.assertIn(f"drillbench.{name}", bound)
        self.assertIn("scripts.research.cheek_policy", bound)
        self.assertEqual([n for n in bound if n.endswith(("serve", "evaluation"))], [])

    def test_the_patients_of_a_round_have_long_seeds(self):
        key = "ab" * 32
        cases = exam.patients(4, key)
        self.assertEqual(cases, exam.patients(4, key))
        seeds = [c.seed for c in cases.values()]
        self.assertEqual(len({s >> 200 for s in seeds}), 4)
        self.assertEqual(
            study.patient(json.loads(json.dumps(asdict(cases["x01.v"])))),
            cases["x01.v"],
        )

    def test_no_robot_of_the_program_skips_a_patient(self):
        exam.Round.new(self.folder, n=2)
        play = exam.Round(self.folder)
        list(play.compare(["tested"]))
        gone = self.folder / "x01.v-tested.json"
        for began in True, False:
            gone.unlink(missing_ok=True)
            if began:
                play.mark("x01.v", "tested").touch()
            else:
                play.mark("x01.v", "tested").unlink()
            body = json.loads(play.open().read_text())
            with self.assertRaisesRegex(ValueError, "has to finish all 2"):
                exam.Round.check(body)

    def test_a_burn_counts_though_the_robot_hangs_up(self):
        exam.Round.new(self.folder, n=2)
        play = exam.Round(self.folder)

        def session(cases, keep, *, make, **pipes):
            play.play("rough", **pipes)

        for left in 2, 1:
            said = iter((dict(shot=dict(j_cm2=20.0)), None))
            self.assertEqual(len(play.remaining("rough")), left)
            with patch.object(study, "meet", lambda case: episode(case, burns=5.0)):
                _, _, wrong = converse((), lambda hello, obs: next(said), session)
            self.assertEqual(len(wrong), 1)
        (row,) = play.ranking()
        self.assertEqual((row["harm"], row["lost"], row["score"]), (2, 0, -1.0))
        body = json.loads(play.open().read_text())
        self.assertEqual(exam.Round.check(body, self.folder), 2)

    def test_what_every_shot_gained(self):
        """Two shots close a vessel here. Each of two places gets both."""
        env = episode(Case(pigment=0.01))
        facts = play(env, policy.Robot())
        found = report.gains(env.trace, facts)
        self.assertEqual([n for n, *_ in found], [1, 1, 2, 2])
        self.assertEqual([gain for _, gain, _ in found[:2]], [0.0, 0.0])
        self.assertAlmostEqual(sum(gain for _, gain, _ in found), facts["closed"])
        mean = report.repeated([dict(gains=found)])
        self.assertEqual(mean[2][:2], (2, 0.5))

    def test_twelve_questions_at_once(self):
        """Six harmed against none are rare, but less so the more one asks. All of them
        count, also those without an answer yet."""
        lines = [
            dict(policy=name, case=k, success=not hurt, harm=hurt)
            for name, harmed in (("tested", 0), ("no_warm", 6), ("colour", 1))
            for k in range(8)
            for hurt in [k < harmed]
        ]
        told = report.compared(lines)
        self.assertEqual((told["no_warm"]["worse"], told["no_warm"]["better"]), (6, 0))
        self.assertAlmostEqual(told["no_warm"]["p"], 2 / 2**6)
        self.assertEqual(len(report.QUESTIONS), 12)
        self.assertAlmostEqual(told["no_warm"]["of_all"], 12 * 2 / 2**6)
        self.assertEqual(told["colour"]["of_all"], 1.0)
        # Nobody gets a better chance than one who was less likely.
        left = report.holm(dict(a=0.021, b=0.02, c=0.03))
        self.assertEqual(left, dict(b=0.24, a=0.24, c=0.3))

    def test_an_episode_again(self):
        exam.Round.new(self.folder, n=2)
        play = exam.Round(self.folder)
        self.assertEqual(list(play.compare(["tested"])), [1, 1])
        self.assertEqual(list(play.compare(["tested"])), [0, 0])
        act = lambda hello, obs: dict(report="handoff")
        converse(
            (), act, lambda cases, keep, *, make, **pipes: play.play("mine", **pipes)
        )
        body = json.loads(play.open().read_text())
        said = self.command("check", "--again", "x02.v-tested")
        self.assertIn("x02.v-tested: computed again, the same", said)
        with patch.object(exam, "film") as film:
            self.command("check", "--again", "x02.v-mine")
        ((record, case),) = (c.args for c in film.call_args_list)
        self.assertEqual((record["case"], case), ("x02.v", play.cases["x02.v"]))
        # A robot of the program chooses its commands itself.
        other = {"tested": lambda: Box(act=lambda o: Report("done"))}
        with patch.dict(policy.POLICIES, other):
            with self.assertRaisesRegex(ValueError, "acts otherwise"):
                exam.again(body, self.folder, "x01.v-tested")
        for name in "x03.v-tested", "x01.v-yours":
            with self.assertRaisesRegex(ValueError, "No record"):
                exam.again(body, self.folder, name)


@unittest.skipUnless(wp.is_cuda_available(), "Minutes without a graphics card")
class Films(unittest.TestCase):
    """The engine itself, with less light and on a coarse grid."""

    @classmethod
    def setUpClass(cls):
        for module in cheek_vessels, cheek_film:
            cls.enterClassContext(patch.object(module, "RAYS", 1 << 20))
        cls.case = Case(
            pigment=0.012,
            nests=((0.0, 0.0), (5.5, 4.0)),
            length_mm=16.0,
            clot_s=3.0,
        )
        rough = cheek.patch(cls.case, pitch_mm=0.1)
        more = dict(rays=1 << 18, seed=5, film=Film(), body=Body())
        cls.skin = Laser(rough, wavelength_nm=595, **more)
        commands = [
            *(Command(shot=Shot(2.5, 20.0)), *[Command((2.0, 0.0))] * 10),
            *(Command(shot=Shot(16.0, 20.0, 50.0, 20.0, -10.0, 50.0)),),
            *[Command()] * 40,
            *(Command(shot=Shot(20.0, 20.0)), *[Command()] * 10),
        ]
        env, album = Cheek(cls.case, engine=cls.skin), []
        for k, command in enumerate(commands):
            seen = cheek_vessels.Watched(env.observe(), album)
            if k in (0, 11):
                _ = seen.image, seen.heat
            env.step(command)
        end = env.result(Report("done"))
        cls.record = cheek_film.as_read(dict(summary=end, trace=env.trace, seen=album))
        cls.film = cheek_film.Film(cls.again(cls.record))

    @classmethod
    def again(cls, record):
        cls.skin.reset()
        return cheek_film.film(record, cls.case, engine=cls.skin)

    def test_it_holds_what_happened(self):
        head, arrays = self.film.head, self.film.arrays
        self.assertEqual(head["result"], self.record["summary"])
        self.assertEqual(head["trace"], self.record["trace"])
        self.assertEqual(len(head["shots"]), 3)
        self.assertEqual([len(s["sprays_s"]) for s in head["shots"]], [0, 2, 0])
        for shot in head["shots"]:
            times, wide = np.array(shot["wet"] or [[0.0, 0.0]]).T
            self.assertTrue((np.diff(times) >= 0).all())
            self.assertEqual(wide[-1], 0)  # dry again
            self.assertEqual(wide.max() > 4, bool(shot["sprays_s"]))
            for start, end in shot["sprays_s"]:
                self.assertAlmostEqual(end - start, 0.05, places=4)
        # Without coolant nothing freezes, and what is frozen stays so.
        for k, cold in enumerate((False, True, True)):
            frozen = arrays[f"frozen{k}"].astype(int)
            self.assertEqual(frozen.shape, arrays[f"cooked{k}"].shape)
            self.assertEqual(bool(frozen.any()), cold)
            self.assertTrue((np.diff(frozen, axis=0) >= 0).all())
        self.assertEqual(arrays["frozen"].shape, arrays["burnt"].shape)
        self.assertGreater(arrays["frozen"][-1].max(), 0)
        for name, times in ("pictures", "scenes_s"), ("around", "states_s"):
            self.assertEqual(len(arrays[name]), len(head[times]))
            self.assertEqual(head[times], sorted(head[times]))
        for k, shot in enumerate(head["shots"]):
            self.assertEqual(shot["ms"], sorted(shot["ms"]))
            self.assertEqual(len(arrays[f"heat{k}"]), len(shot["ms"]))
            self.assertEqual(len(arrays[f"walls{k}"]), len(shot["walls_ms"]))
            sides = arrays[f"cooked_walls{k}"]
            self.assertEqual(sides.shape, arrays[f"walls{k}"].shape[:2])
            # What is cooked stays cooked, and the last shot cooks some of it.
            self.assertFalse((sides[:-1] & ~sides[1:]).any())
            self.assertEqual(bool(sides[-1].any()), k > 0)
            self.assertEqual(arrays[f"tissue{k}"].shape, arrays[f"heat{k}"].shape[1:])
            self.assertAlmostEqual(sum(shot["where"].values()), 1.0, delta=2e-3)
            self.assertGreater(min(shot["where"].values()), 0.0)
            glow = arrays[f"light{k}"] / head["light_step"]
            self.assertEqual(glow.shape, arrays[f"heat{k}"].shape[1:])
            # Light that is thrown back adds to what falls in. Half a millimetre beside
            # the beam there is little.
            high, middle = glow[:4], glow.shape[1] // 2
            within = high[:, middle - 2 : middle + 3].mean()
            self.assertGreater(within, 1.0)
            self.assertLess(high[:, :2].mean(), within / 2)

    def test_the_last_shot_burns_and_the_cooled_one_does_not(self):
        burnt, states = self.film.arrays["burnt"], self.film.head["states_s"]
        last_s = self.film.head["shots"][-1]["lit_s"]
        before = [k for k, t in enumerate(states) if t < last_s]
        self.assertLess(burnt[before].max(), 255 * cheek_vessels.BURNT)
        self.assertGreater(burnt[-1].max(), 255 * cheek_vessels.BURNT)
        self.assertEqual(self.record["summary"]["verdict"], "burned")
        # The cut goes through the burn, and so does the one of the shot before it.
        hurt, shots = self.record["summary"]["hurt_mm"], self.film.head["shots"]
        self.assertEqual({s["through"] for s in shots}, {"injury"})
        (left, y), _ = shots[2]["line"]
        self.assertEqual(shots[1]["line"][0][1], y)
        self.assertTrue(shots[2]["injured_mm"])
        for x in shots[2]["injured_mm"]:
            self.assertIn([x, y], hurt)
        cooked = self.film.arrays["cooked2"][:, :5] / 255  # of the epidermis
        step = (shots[2]["line"][1][0] - left) / cooked.shape[2]
        worst = [
            cooked[:, :, round((x - 0.5 - left) / step) :][:, :, : round(1 / step)]
            for x, v in hurt
            if v == y and left <= x - 0.5
        ]
        self.assertGreater(max(w[-1].mean() for w in worst), 0.5)
        self.assertLess(max(w[0].mean() for w in worst), 0.5)

    def test_an_open_vessel_is_pale_and_then_red_again(self):
        pale, shut = (self.film.arrays[k] for k in ("pale", "around"))
        open_ = shut[-1] < 255 * cheek_vessels.ROUND - 1
        was = pale[:, open_].any(axis=1)
        self.assertTrue(was.any())
        self.assertFalse(was[0])

    def test_another_course_is_no_film(self):
        for change in (
            lambda r: r["trace"][11]["shot"].update(j_cm2=15.0),
            lambda r: r["seen"][0].__setitem__(2, "0" * 16),
            lambda r: r["summary"].update(closed=1.0),
        ):
            wrong = deepcopy(self.record)
            change(wrong)
            with self.assertRaises(ArithmeticError):
                self.again(wrong)


class Constants(unittest.TestCase):
    def rows(self, noise=0.0):
        """Places on skins that follow the robot's rules, up to some noise."""
        random, rows = np.random.default_rng(5), []
        for k in range(40):
            here = random.uniform(0.35, 0.8)
            darkest = here + random.uniform(0.0, 0.1)
            first = 1 / (0.12 * darkest - 0.008) * math.exp(noise * random.normal())
            rises = [0.0, *random.uniform(5, 30, 2)]
            burns = [first * (1 - t / 100) for t in rises]
            tried = {}
            for spot, kept in ("place", 70), ("plain", 80):
                part = kept * (1 / first - 0.12 * (darkest - here))
                tried[spot] = dict(here=here, warm_c=policy.TEST_J_CM2 * part)
            rows.append(
                dict(
                    chart=("I", "II")[here > 0.6],
                    **tried,
                    darkest=darkest,
                    burns=burns,
                    rises_c=rises,
                    burns_without=first / 1.25,
                )
            )
        return rows

    def test_what_the_robots_know_is_found_again(self):
        found = rates.fit(self.rows())
        for key, value in (
            ("warm_c", 70),
            ("dark", 0.12),
            ("light", -0.008),
            ("heat_c", 100),
        ):
            self.assertAlmostEqual(found[key] / value, 1, places=4, msg=key)
        for key in "weak_shot", "weak_shot_elsewhere", "colour", "later_shots":
            self.assertLess(found["sd_percent"][key], 0.01)
        self.assertEqual(set(found["gain"]), {1.25})
        chart = dict(found["chart"])
        self.assertEqual(list(chart), ["I", "II"])
        self.assertGreater(chart["I"], chart["II"])

    def test_the_robots_use_what_was_measured(self):
        """Within one percent, for they have fewer digits."""
        table = Path(__file__).resolve().parents[1] / "benchmarks/cheek-rates.json"
        table = json.loads(table.read_text())
        self.assertEqual(table["drawn"], dict(patients=16, source=[2027, 0]))
        found, mine = rates.fit(table["patients"]), policy.RATES
        for key in "warm_c", "heat_c":
            self.assertAlmostEqual(found[key], table["fit"][key], places=6)
            self.assertAlmostEqual(getattr(mine, key) / found[key], 1, delta=0.01)
        for darkness in 0.3, 0.5, 0.9:
            here = mine.light + mine.dark * darkness
            there = found["light"] + found["dark"] * darkness
            self.assertAlmostEqual(here / there, 1, delta=0.01)
        for (kind, dose), (same, measured) in zip(mine.chart, found["chart"]):
            self.assertEqual(kind, same)
            self.assertAlmostEqual(dose / measured, 1, delta=0.01)
        # A weak shot on the very place tells more than one elsewhere, and that more
        # than the chart or the colour.
        sd = found["sd_percent"]
        self.assertLess(sd["weak_shot"], sd["weak_shot_elsewhere"])
        self.assertLess(sd["weak_shot_elsewhere"], min(sd["chart"], sd["colour"]))

    def test_noise_is_told(self):
        self.assertAlmostEqual(
            rates.fit(self.rows(noise=0.05))["sd_percent"]["colour"], 5, delta=1.5
        )

    def test_the_dose_with_which_something_comes_up(self):
        for guess in 2.0, 8.0, 30.0:
            found = rates.rising(lambda dose: dose**3 / 1e3, 0.5, guess)
            self.assertAlmostEqual(found / 500 ** (1 / 3), 1, delta=0.01)

    def test_how_they_are_measured(self):
        """On the stand-in, which burns at 20 J/cm2, and at 12 if no coolant came."""
        case = Case(pigment=0.02, output=0.8, nests=((-3.2, -3.2), (3.2, 3.2)))
        self.enterContext(
            patch.object(rates, "machine", lambda case, device: Skin(case, times=1))
        )
        row = rates.measure(case, None)
        self.assertAlmostEqual(row["burns"][0], 20 / 0.8, delta=1.0)
        self.assertLess(row["burns"][1], 0.95 * row["burns"][0])
        self.assertGreater(row["rises_c"][1], 5)
        self.assertEqual(row["rises_c"][0], 0)
        self.enterContext(patch.object(window, "ENOUGH", 0.4))  # one of two nests
        bench = rates.Bench(replace(case, output=1.0), None)
        room = {
            (r["pulse_ms"], r["spray_ms"], r["after_ms"]): r
            for r in window.windows(bench, (-3.2, -3.2), window.settings(True))
        }
        self.assertEqual(len(room), len(window.SPRAYS) + len(window.PULSES_MS))
        for spray_ms, burns in (0, 12), (80, 20):
            found = room[policy.PULSE_MS, spray_ms, 0]
            self.assertAlmostEqual(found["burns_j_cm2"], burns, delta=0.05 * burns)


if __name__ == "__main__":
    unittest.main()
