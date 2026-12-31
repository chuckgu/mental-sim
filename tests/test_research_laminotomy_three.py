"""Version 3 adds wax on the burr. Without it the water of version 2 is unchanged."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from drillbench.studio import laminotomy_three as three
from drillbench.studio.blood import Blood
from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.lamina import RADIUS
from drillbench.studio.live import Motion
from drillbench.studio.occult import Control, Feed, Rig
from drillbench.studio.sheath import JetFlow, from_lens
from drillbench.studio.wax import Film, Wax
from drillbench.studio.wound import Lesion, Wound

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


class Water(unittest.TestCase):
    def test_without_wax_it_is_version_2_bit_by_bit(self):
        f, w, _ = groove(JetFlow, Wound)
        g, v, _ = groove(three._Flow, three._Wound, vein_mm=(0.0, -19 / 6))
        self.assertTrue(w.lumen)
        b, c = Blood(f), Blood(g)
        for feed in (Feed(), Feed(vacuum_mmhg=-80), Feed(irrigation=False)):
            r, s = f.drive(feed, w.model), g.drive(feed, v.model)
            self.assertEqual(r, s)
            b.advance(r.dt_s)
            c.advance(s.dt_s)
        for key in ("face", "phi", "ports", "rates"):
            one, two = (getattr(q, key).numpy().tobytes() for q in (f, g))
            self.assertEqual(one, two, key)
        self.assertEqual(b.report(), c.report())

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
        env._case, env._waited = three.Case(rise_mm=0.3), 0
        bath = SimpleNamespace(load_mm3=0.0)
        drive = SimpleNamespace(rpm=0.0, tip=three.TOP + np.array([0, 0, 4.8]))
        env.entry = SimpleNamespace(bath=bath)
        env.machine = SimpleNamespace(world=SimpleNamespace(drive=drive))
        ask = three.Command(Motion(), Control(), wax=True)
        for _ in range(99):
            env._admit(ask)
        self.assertEqual(bath.load_mm3, 0.0)
        env._admit(ask)
        self.assertEqual(bath.load_mm3, three.LOAD_MM3)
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
