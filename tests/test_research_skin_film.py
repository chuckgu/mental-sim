"""Coolant that lasts as long as its liquid, and the body that warms the skin again."""

import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from drillbench.engine import wp
from drillbench.skin import Beam, Body, Film, Laser, Patch, Spray, Vessel
from drillbench.skin.film import COLDER_C, FROZEN_C
from drillbench.skin.heat import AIR, INSULATED, Boundary, Heat, Mesh
from drillbench.skin.materials import THERMAL
from scripts.research import skin_cold as cold
from scripts.research import skin_film as study

COLD = dict(film=Film(), body=Body())
ACROSS = (-0.29, 0.0), (0.29, 0.0)


def strip():
    return Patch(
        (0.6, 0.4),
        pitch_mm=0.02,
        dz_mm=0.01,
        vessels=[Vessel(((0.0, -0.20, 0.30), (0.0, 0.20, 0.30)), 0.1)],
    )


def laser(device="cpu", **kw):
    return Laser(strip(), rays=8192, device=device, **kw)


def dermis(layers, pitch_mm, flow_per_s=0.0):
    """Nothing but dermis, one cell wide."""
    mesh = Mesh.uniform(THERMAL["dermis"], (layers, 1, 1), pitch_mm)
    flow = np.full(mesh.shape, flow_per_s, np.float32)
    return Mesh(mesh.k, mesh.c, mesh.pitch_mm, mesh.dz_mm, mesh.water_kg_m3, flow)


class Warmth(TestCase):
    def test_skin_at_rest_stays_as_it_is(self):
        s = laser(**COLD)
        s.wait(100.0)
        self.assertLess(abs(s.surface_c(15.0) - s.heat.initial_c).max(), 1e-3)
        self.assertEqual(s.balance()["blood_j"], 0.0)

    def test_blood_brings_back_what_is_missing_at_its_own_rate(self):
        flow = 0.0023
        heat = Heat(dermis(20, 0.1, flow), device="cpu")
        heat.start(heat.initial_c - 4.0)
        for _ in range(60):
            heat.advance(1.0, bath=INSULATED)
        left = heat.initial_c - heat.temperatures()
        np.testing.assert_allclose(left, 4.0 * math.exp(-60 * flow), rtol=1e-4)
        book = heat.balance()
        gone = 4.0 - float(left.mean())
        area_m2, depth_m = 1e-8, 2e-3
        joules = gone * area_m2 * depth_m * THERMAL["dermis"].capacity
        self.assertAlmostEqual(book["blood_j"] / joules, 1.0, places=3)
        self.assertLess(book["relative"], 1e-4)

    def test_blood_cools_what_the_light_has_warmed(self):
        heat = Heat(dermis(10, 0.1, 0.1), device="cpu")
        heat.start(heat.initial_c + 20.0)
        heat.advance(5.0, bath=INSULATED)
        left = float(heat.temperatures().mean()) - heat.initial_c
        self.assertAlmostEqual(left, 20.0 * math.exp(-0.5), places=3)
        self.assertLess(heat.balance()["blood_j"], 0.0)

    def test_heat_comes_up_from_below_the_patch(self):
        cold, seconds = Boundary(math.inf, 13.0), 60.0
        material = THERMAL["dermis"]
        alpha = material.alpha_mm2_s * 1e-6
        # The heat that leaves a body without end, from Carslaw and Jaeger.
        exact = 2 * material.k * 20.0 * math.sqrt(seconds / (math.pi * alpha))
        taken = {}
        for name, depth in (("patch", 2.0), ("body", 12.0)):
            heat = Heat(dermis(40, 0.05).deepen(depth, 1.3), device="cpu")
            heat.advance(seconds, bath=cold)
            taken[name] = float(heat.transfer.numpy().sum()) / 0.05e-3**2 / exact
        self.assertAlmostEqual(taken["body"], 1.0, delta=0.02)
        self.assertLess(taken["patch"], 0.75)

    def test_light_and_heat_add_up_with_a_body_below(self):
        s = laser(**COLD)
        s.fire(Beam(7.0, 6.0), 10.0, Spray(30.0, 20.0))
        s.wait(3.0)
        self.assertGreater(s.heat.mesh.deep, 0)
        self.assertLess(s.balance()["relative"], 1e-3)
        self.assertLess(s.coolant.balance()["relative"], 1e-3)


class Liquid(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = study.run()
        cls.misses = study.misses(cls.found)

    def test_a_short_spray_is_gone_sooner_than_a_long_one(self):
        gone = [r["film_gone_s"] for r in self.found["skin"]]
        self.assertEqual(gone, sorted(gone))
        self.assertGreater(gone[-1], 10 * gone[0])
        # Warm skin boils it away faster than a block of plastic at 20 C does.
        plastic = {r["spray_ms"]: r["film_gone_s"] for r in self.found["plastic"]}
        for r in self.found["skin"]:
            if r["spray_ms"] in plastic:
                self.assertLess(r["film_gone_s"], plastic[r["spray_ms"]])

    def test_it_stays_as_near_to_the_measurements_as_the_document_says(self):
        most = dict(
            plastic_below_zero_percent=35,
            plastic_film_gone_percent=40,
            rings_c=6.0,
            skin_after_laser_c=4.5,
            epoxy_below_zero_percent=35,
            epoxy_lowest_c=11.0,
        )
        self.assertEqual(set(self.misses), set(most))
        for name, limit in most.items():
            self.assertLess(self.misses[name], limit, name)
        low, high = self.found["copper"]["measured_kj_m2"]
        self.assertTrue(low <= self.found["copper"]["taken_kj_m2"] <= high)

    def test_less_arrives_away_from_the_middle(self):
        film = Film()
        share = film.share([0.0, 2.0, 3.5, 5.0, 8.0, 11.5, 11.6])
        self.assertAlmostEqual(float(share[0]), 1.0)
        self.assertTrue((np.diff(share) < 0).all())
        self.assertEqual(share[-1], 0.0)
        self.assertLess(share[2], 0.6)  # at the rim of a 7 mm beam

    def test_two_sprays_in_a_row_are_one_long_spray(self):
        taken = []
        for parts in ((60.0,), (30.0, 30.0)):
            c = study.skin(0.07, 33.0, Film())
            for ms in parts:
                c.spray(ms)
            c.go(1.0)
            taken.append((c.taken(), c.gone()))
        np.testing.assert_allclose(taken[0], taken[1], rtol=1e-3)

    def test_skin_that_is_still_cold_is_below_zero_for_longer(self):
        c = study.skin(0.07, 33.0, Film())
        longest = []
        for _ in range(4):
            c.film.frost.zero_()
            c.spray(30.0)
            c.go(0.97)
            longest.append(float(c.film.frost_s()[0, 0]))
        self.assertEqual(longest, sorted(longest))
        self.assertGreater(longest[-1], 1.2 * longest[0])

    def test_it_counts_the_longest_stay_below_zero_and_all_of_them(self):
        c = study.skin(0.07, 33.0, Film())
        for ms in (50.0, 20.0):
            c.spray(ms)
            c.go(1.0)
        longest, total = (float(c.film.frost_s(t)[0, 0]) for t in (False, True))
        self.assertGreater(total, longest * 1.1)
        self.assertLess(total, longest * 2.0)
        self.assertFalse(c.film.settle())

    def test_what_is_not_a_film_is_refused(self):
        for bad in (
            dict(supply_w_m2=0.0),
            dict(loss_w_m2=-1.0),
            dict(floor=1.5),
            dict(sigma_mm=math.inf),
            dict(pool=Boundary(0, -32.4)),
        ):
            with self.assertRaises(ValueError):
                Film(**bad)
        for bad in (dict(depth_mm=0.0), dict(growth=0.5), dict(flow_per_s={"fat": -1})):
            with self.assertRaises(ValueError):
                Body(**bad)


class Injury(TestCase):
    """What the cold kills is told from the lowest temperature that a cell has had."""

    def test_it_tells_the_sprays_that_did_harm_from_those_that_did_none(self):
        """In a culture of human skin, and how much of it was dead."""
        shares = []
        for ms, dead in study.DEAD.items():
            share, _ = study.frozen(study.CULTURE_MM, 25.0, ms, Film())
            self.assertEqual(share >= 0.5, dead >= 0.5, ms)
            shares.append(share)
        self.assertEqual(shares, sorted(shares))
        self.assertEqual(shares[-1], 1.0)

    def test_the_engine_counts_the_same_cells(self):
        s = laser(**COLD)
        self.assertEqual(s.damage()["epidermis"].fraction_frozen.max(), 0.0)
        for ms in 50.0, 200.0:
            s.reset()
            s.spray(Spray(ms, 0.0))
            s.wait(0.5)
            count = s.damage()["epidermis"].fraction_frozen
            share, _ = study.frozen(float(s.patch.epidermis_mm.max()), 33.0, ms, Film())
            # One layer of cells is an eighth of it.
            self.assertAlmostEqual(float(count.max()), share, delta=0.13)
            # And so does a cut through the skin.
            cut = s.cut(ACROSS)
            above = cut.z_mm < s.patch.epidermis_mm.max()
            others = s.damage()["epidermis"].fraction_colder
            self.assertEqual(others.shape, (*count.shape, 2))
            for limit, told in zip((FROZEN_C, *COLDER_C), (count, *others.T)):
                cold = (cut.coldest_c[above] <= limit).mean()
                self.assertAlmostEqual(cold, float(told.max()), places=6)

    def test_a_cut_keeps_the_lowest_temperature(self):
        s = laser(seed=3, **COLD)
        s.spray(Spray(30.0, 0.0))
        told = s.fire(Beam(7.0, 8.0), 10.0, Spray(50.0, 20.0), section=ACROSS)
        s.wait(0.2)
        t, low = told.section.temperature_c, told.section.coldest_c
        self.assertLess(low.min(), 0)
        self.assertTrue((np.diff(low, axis=0) <= 1e-4).all())
        # It is not above what was seen. A wall shows the heat at its surface, which is
        # not quite that of the cell.
        seen = np.minimum.accumulate(t, axis=0)
        self.assertLess((low - seen).max(), 0.3)
        # Where it still fell it is not far below either, seen every 1 or 5 ms.
        fell = low[-1] < low[0] - 0.1
        self.assertGreater(fell.sum(), 100)
        self.assertLess((seen - low)[-1][fell].max(), 1.0)
        # The next reading goes on from there, in large cells and in small ones.
        self.assertTrue((s.cut(ACROSS).coldest_c <= low[-1] + 1e-3).all())


class Plain(TestCase):
    """Skin without vessels: what it stands, and what many sprays do to it."""

    def test_skin_gets_colder_with_every_spray_until_it_freezes(self):
        self.enterContext(patch.multiple(cold, EVERY_S=(5.0,), AGAIN_MS=(80,), TIMES=4))
        (row,) = cold.again()
        self.assertEqual(row["before_c"], sorted(row["before_c"], reverse=True))
        self.assertEqual([v >= 0.5 for v in row["frozen"]], [False] * 3 + [True])

    def test_coolant_before_and_after_the_light_lets_it_stand_more(self):
        """Of this light a tenth stays in the epidermis, and nothing below it."""
        skin = Patch((cold.HZ, cold.HZ), pitch_mm=cold.HZ)
        mesh = Mesh.from_patch(skin, 1, np.ones(len(skin.z), int))
        cells = np.arange(round(cold.EPIDERMIS_MM / cold.HZ))
        light = np.zeros(len(mesh.dz_mm))
        light[cells] = 0.1 / len(cells)
        self.enterContext(
            patch.multiple(
                cold,
                pencil=lambda *a, **k: (light, mesh, cells, None),
                central=lambda dose, mm: dose,
            )
        )
        skin = cold.Column(595, 7.0, 0.02, 0.01, "cpu")
        how = (0, 0), (30, 0), (30, 10), (80, 50)
        stands = [skin.burns(40.0, *ms) for ms in how]
        self.assertEqual(stands, sorted(stands))
        self.assertGreater(stands[1], 1.3 * stands[0])
        for dose, burnt in (0.97, False), (1.03, True):
            share, _ = skin.shares(dose * stands[1], 40.0, 30.0)
            self.assertEqual(share >= cold.HALF, burnt)


class Together(TestCase):
    def shot(self, s):
        s.spray(Spray(30.0, 0.0))
        s.fire(Beam(7.0, 8.0), 10.0, Spray(50.0, 20.0))
        s.spray(Spray(20.0, 0.0))
        s.wait(2.0)
        return s.heat.temperatures(), s.coolant.frost_s(), s.heat.history.numpy()

    def test_after_a_reset_it_gives_the_same_bits(self):
        s = laser(seed=3, **COLD)
        first = self.shot(s)
        s.reset()
        self.assertFalse(s.coolant.active)
        for a, b in zip(first, self.shot(s)):
            np.testing.assert_array_equal(a, b)

    def test_cold_skin_stands_more_light(self):
        worst = []
        for ms in (0.0, 30.0):
            s = laser(seed=3, **COLD)
            s.fire(Beam(7.0, 14.0), 10.0, Spray(ms, 20.0) if ms else None)
            s.wait(1.0)
            worst.append(float(s.damage()["epidermis"].max_omega.max()))
        self.assertLess(worst[1], worst[0])

    def test_without_film_and_body_nothing_is_new(self):
        s = laser(seed=3)
        self.assertIsNone(s.coolant)
        self.assertIsNone(s.heat.flow)
        self.assertEqual((s.heat.mesh.deep, s.air), (0, AIR))
        s.fire(Beam(7.0, 6.0), 10.0, Spray(30.0, 20.0))
        self.assertNotIn("blood_j", s.balance())

    def test_the_card_says_the_same(self):
        if not wp.is_cuda_available():
            self.skipTest("No graphics card")
        for a, b in zip(
            *(self.shot(laser(d, seed=3, **COLD)) for d in ("cpu", "cuda:0"))
        ):
            np.testing.assert_allclose(a, b, atol=0.02, rtol=0.02)
