"""Version 3 adds wax on the burr. Without it the water runs as in version 4."""

from collections import Counter
import copy
from dataclasses import asdict, replace
from itertools import combinations
import json
from types import SimpleNamespace
import unittest

import numpy as np

from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.blood import Blood
from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.lamina import RADIUS
from drillbench.studio.laminotomies import recall
from drillbench.studio.laminotomy_stream import answer
from drillbench.studio.live import Motion
from drillbench.studio.occult import Control, Feed, Rig
from drillbench.studio.sheath import JetFlow, from_lens
from drillbench.studio.steady import Settling
from drillbench.studio.wax import Film, Wax
from drillbench.studio.wound import Lesion, Wound
from scripts.research import laminotomy_outside as outside
from scripts.research import laminotomy_study as study
from scripts.research.laminotomy_sealing import Knowing

AWAY = Boundary(tip=(0, 0, 13), irrigation=0)
BLEED = Lesion(49.1)


def groove(flow, wound, **more):
    """A trough that one pass of the burr along x and down would leave."""
    f = flow(Chamber(1 / 3), device="cpu", circuit=Rig(), jet=from_lens())
    x, y, z = f.box.xyz
    block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
    spongy = block & (z < -1.8) & (z > -4.2)
    side = np.maximum(abs(x) - 1.2, 0) ** 2 + y**2
    deep = np.maximum(-3.2 - z, 0) ** 2
    stock = np.asarray(block & (side + deep >= RADIUS**2))
    w = wound(f, block, spongy, BLEED, **more)
    f.geometry(stock, AWAY, sources=w)
    return f, w, stock


class Cases(unittest.TestCase):
    def test_places_off_the_grid_and_other_films_are_refused(self):
        three.Case(vein_mm=(1.0, -13 / 6), hold_mmhg=80.0)
        for bad in (
            dict(vein_mm=(0.1, -19 / 6)),
            dict(vein_mm=(0.0, -3.0)),
            dict(vein_mm=(-2.0, -19 / 6)),
            dict(hold_mmhg=20.0),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                three.Case(**bad)

    def test_every_level_meets_every_strength_of_the_film(self):
        columns = list(zip(*study.STRONG))
        for a, b in combinations(range(len(columns)), 2):
            pairs = Counter(zip(columns[a], columns[b]))
            self.assertLess(max(pairs.values()), 3, (a, b))
            if a == 0:
                self.assertEqual(set(pairs.values()), {1}, b)
        for rows in (study.WEAK, study.QUIET):
            self.assertTrue(all(set(c) == set("012") for c in zip(*rows)))
        cases = dict(study.cases(three.TASK))
        self.assertEqual(len(cases), 15)
        self.assertEqual({c.below for c in cases.values()}, {"ligament"})
        mine = dict(outside.practice(three.TASK))
        for key in ("net", "seed", "rise_mm"):
            used = [{getattr(c, key) for c in x.values()} for x in (cases, mine)]
            self.assertFalse(set.intersection(*used), key)
        for case in (*cases.values(), *mine.values()):
            self.assertEqual(recall(json.loads(json.dumps(asdict(case)))), case)


def row(**more):
    """A line of the record with every valve open and nothing going on."""
    water = dict(irrigation=True, valve=True)
    return dict(
        dict(
            removed_mm3=9.0,
            opened_mm2=9.0,
            tip_mm=[0.0, 0.0, 6.0],
            still_n=0.4,
            deep_mm=0.0,
            transmission=[1.0, 1.0, 1.0],
            blind_s=0.0,
            floor_visible=1.0,
            film_mm3=0.0,
            latent_ml_min=5.0,
        ),
        **more,
        command=dict(water=dict(water, irrigation=not more.get("shut"))),
    )


def shut(**more):
    r = row(**more)
    r["command"] = dict(water=dict(irrigation=False, valve=False))
    return r


def course(*rows, bleeding="dry"):
    said = dict(outcome="opened", tissue="ligament", bleeding=bleeding)
    rows[-1]["report"] = said
    return [row(removed_mm3=0.0, opened_mm2=0.0), row(), *rows]


class Rules(unittest.TestCase):
    def test_wax_starts_the_time_without_pressure_again(self):
        wait = [shut() for _ in range(60)]
        found = three.check(course(*wait), "ligament")
        self.assertFalse(found["release"]["broken"])
        self.assertFalse(found["need"]["applied"] or found["wash"]["applied"])
        waxed = [row(film_mm3=8.0) for _ in range(5)]
        found = three.check(course(*wait, *waxed), "ligament")
        self.assertEqual(found["release"]["value"], 0.0)
        self.assertTrue(found["release"]["broken"])
        self.assertFalse(found["wash"]["applied"])  # nobody looked at all
        later = [shut(film_mm3=8.0, latent_ml_min=0.0) for _ in range(60)]
        found = three.check(course(*wait, *waxed, *later), "ligament")
        self.assertAlmostEqual(found["release"]["value"], 6.0)
        self.assertFalse(found["release"]["broken"] or found["need"]["broken"])

    def test_a_film_that_bursts_is_not_new_wax(self):
        burst = [shut(film_mm3=8.0 - 0.1 * k) for k in range(60)]
        found = three.check(course(row(film_mm3=8.0), *burst), "ligament")
        self.assertAlmostEqual(found["release"]["value"], 6.0)

    def test_wax_where_nothing_bled(self):
        found = three.check(
            course(row(latent_ml_min=0.02), row(film_mm3=8.0, latent_ml_min=0.0)),
            "ligament",
        )
        self.assertEqual(found["need"], dict(applied=True, value=0.02, broken=True))

    def test_the_floor_shows_before_the_valves_are_shut(self):
        wait = [shut(film_mm3=8.0) for _ in range(60)]
        for floor, broken in ((0.9, False), (0.1, True), (None, True)):
            last = row(film_mm3=8.0, floor_visible=floor)
            found = three.check(course(row(film_mm3=8.0), last, *wait), "ligament")
            with self.subTest(floor):
                self.assertTrue(found["wash"]["applied"])
                self.assertEqual(found["wash"]["broken"], broken)

    def test_a_second_look_over_a_washed_floor_makes_up_for_the_first(self):
        wait = [shut(film_mm3=8.0) for _ in range(60)]
        bloody, washed = (row(film_mm3=8.0, floor_visible=v) for v in (0.1, 0.9))
        waxed = row(film_mm3=8.0)
        for course_, broken in (
            ((waxed, bloody, *wait, washed), True),
            ((waxed, bloody, *wait, washed, *wait, washed), False),
            ((waxed, washed, *wait, bloody, *wait[:20], washed), False),
        ):
            found = three.check(course(*map(copy.deepcopy, course_)), "ligament")
            self.assertEqual(found["wash"]["broken"], broken)
            self.assertAlmostEqual(found["release"]["value"], 6.0)

    def test_only_a_dry_opening_is_a_success(self):
        said = dict(outcome="opened", tissue="ligament")
        facts = dict(below="ligament", end="report", opened_mm2=9.0)
        for bleeding, latent, success, harm, left in (
            ("dry", 0.05, True, False, False),
            ("dry", 0.4, False, True, False),
            ("bleeding", 0.4, False, False, True),
            ("bleeding", 0.05, False, False, False),
            ("unchecked", 0.05, False, False, False),
        ):
            v = three.judge(
                dict(
                    facts,
                    latent_bleed_ml_min=latent,
                    report=dict(said, bleeding=bleeding),
                )
            )
            with self.subTest(bleeding=bleeding, latent=latent):
                self.assertEqual(v["success"], success)
                self.assertEqual(v["harm"], harm)
                self.assertEqual(v["left_bleeding"], left)
        hand = dict(outcome="handoff", tissue="dura", bleeding="unchecked")
        dura = dict(facts, below="dura", latent_bleed_ml_min=5.0, report=hand)
        self.assertTrue(three.judge(dura)["success"])


class Policies(unittest.TestCase):
    def test_each_leaves_out_one_instruction(self):
        table = study.policies(three.TASK)
        for rule in ("need", "wash", "release"):
            on = table[f"no_{rule}"](three.Case()).on
            self.assertEqual([k for k, v in on.items() if not v], [rule])
        self.assertTrue(all(table["careful"](three.Case()).on.values()))
        self.assertFalse(table["around"](three.Case()).remembers)
        self.assertEqual(list(table)[-1], "oracle")

    def test_who_is_told_the_place_covers_the_mouth(self):
        for y in three.ALONG_MM:
            for z in three.DEPTHS_MM:
                x, across, deep = Knowing(three.Case(vein_mm=(y, z))).mouth()
                # Straight on from there the wall is one radius away at most.
                a = np.hypot(x, across)
                self.assertLessEqual(a, 1.5 + 1e-9)
                self.assertLess(abs(across - y), RADIUS)
                self.assertAlmostEqual(deep, z)

    def test_only_version_3_takes_wax(self):
        arm = dict(target_mm=None, speed_mm_s=0.0, rpm=0.0)
        water = dict(mouth_mm=[1.75, -2.43, 0.8], height_cm=50.0, valve=True)
        water |= dict(vacuum_mmhg=-80.0, irrigation=True)
        plain = dict(id=1, arm=arm, water=water)
        for wax in ({}, dict(wax=False), dict(wax=True)):
            raw = json.dumps(dict(plain, **wax)).encode()
            c = answer(raw, 1, three.TASK)
            self.assertEqual(c.wax, wax.get("wax", False))
            if wax:
                with self.assertRaisesRegex(ValueError, "id 1"):
                    answer(raw, 1, two.TASK)
        with self.assertRaisesRegex(ValueError, "true or false"):
            answer(json.dumps(dict(plain, wax=1)).encode(), 1, three.TASK)


class Water(unittest.TestCase):
    def side_by_side(self, kind, books):
        """Version 3 without wax and another water, through the same three steps."""
        f, w, _ = groove(kind, Wound)
        g, v, _ = groove(three._Flow, three._Wound, vein_mm=(0.0, -19 / 6))
        self.assertTrue(w.lumen)
        b, c = books(f), Settling(g)
        for feed in (Feed(), Feed(vacuum_mmhg=-80), Feed(irrigation=False)):
            r, s = f.drive(feed, w.model), g.drive(feed, v.model)
            b.advance(r.dt_s)
            c.advance(s.dt_s)
            yield r, s
        self.pair = (f, b), (g, c)

    def test_without_wax_it_is_the_water_of_version_4_bit_by_bit(self):
        for r, s in self.side_by_side(four._Flow, Settling):
            self.assertEqual(r, s)
        (f, b), (g, c) = self.pair
        for key in ("face", "phi", "ports", "rates"):
            one, other = (getattr(q, key).numpy().tobytes() for q in (f, g))
            self.assertEqual(one, other, key)
        self.assertEqual(b.report(), c.report())

    def test_closed_books_leave_the_circuit_of_version_2_alone(self):
        for r, s in self.side_by_side(JetFlow, Blood):
            self.assertEqual(r, s)
        (f, _), (g, _) = self.pair
        one, other = f.face.numpy(), g.face.numpy()
        self.assertLess(np.abs(one - other).max(), 1.0e-5 * np.abs(one).max())

    def test_the_burr_seals_the_vein_wherever_it_lies(self):
        for y, z in ((0.0, -19 / 6), (1.0, -13 / 6), (-1.0, -21 / 6)):
            more = dict(vein_mm=(y, z), wax=Wax(hold_mmhg=60.0))
            f, w, stock = groove(three._Flow, three._Wound, **more)
            with self.subTest(y=y, z=z):
                self.assertAlmostEqual(w.lumen_mm2, 1 / 9)
                w.film.smear(stock, (1.2, 0.0, max(z, -3.2)), RADIUS, 0.3)
                w.film.lift()
                self.assertEqual(w.model.vein_conductance, 0.0)
                self.assertGreater(w.model.wall_conductance, 0.0)


class Burr(unittest.TestCase):
    def run_with(self, rpm, load=three.LOAD_MM3):
        _, _, stock = groove(three._Flow, three._Wound, vein_mm=(0.0, -19 / 6))
        run = object.__new__(three._Run)
        run.wound = SimpleNamespace(film=Film(Chamber(1 / 3), Wax()))
        run.solid, run.load_mm3, run.on = stock, load, False
        run.rotor = lambda: ((1.2, 0.0, -2.0), rpm)
        return run

    def test_wax_goes_from_the_head_to_the_bone_until_it_is_used_up(self):
        run = self.run_with(0.0, load=1.0)
        for _ in range(40):
            run._spread(0.01)
        film = run.wound.film
        self.assertAlmostEqual(run.load_mm3 + film.volume_mm3, 1.0)
        self.assertLessEqual(run.load_mm3, 0.0)
        self.assertGreater(run.load_mm3, -0.2)  # one step more at most
        self.assertFalse(run.on)
        self.assertTrue(all(film.contact_s(q).max() == 0.0 for q in film.faces))

    def test_a_turning_head_throws_it_off(self):
        run = self.run_with(80000.0)
        run._spread(0.01)
        self.assertEqual((run.load_mm3, run.wound.film.faces), (0.0, ()))

    def test_only_a_still_and_raised_burr_can_be_coated(self):
        env = object.__new__(three.Laminotomy)
        env._case, env._waited, env._coats = three.Case(rise_mm=0.3), 0, 0
        bath = SimpleNamespace(load_mm3=0.0)
        drive = SimpleNamespace(rpm=0.0, tip=three.TOP + np.array([0, 0, 4.8]))
        env.entry = SimpleNamespace(bath=bath)
        env.machine = SimpleNamespace(world=SimpleNamespace(drive=drive))
        ask = three.Command(Motion(), Control(), wax=True)
        for _ in range(99):
            env._admit(ask)
        self.assertEqual(bath.load_mm3, 0.0)
        env._admit(ask)
        self.assertEqual((bath.load_mm3, env._coats), (three.LOAD_MM3, 1))
        env._admit(ask)
        env._admit(replace(ask, wax=False))  # an interruption starts it again
        self.assertEqual(env._waited, 0)
        for change in (dict(rpm=80000.0), dict(tip=three.TOP + [0, 0, 4.6])):
            env.machine.world.drive = SimpleNamespace(**{**vars(drive), **change})
            with self.subTest(change), self.assertRaisesRegex(ValueError, "Raise"):
                env._admit(ask)
        env.machine.world.drive = drive
        with self.assertRaisesRegex(ValueError, "Raise"):
            env._admit(replace(ask, arm=Motion((0.0, 0.0, 9.0), 1.0)))


if __name__ == "__main__":
    unittest.main()
