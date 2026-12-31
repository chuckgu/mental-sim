"""A waxed wound must inject exactly the blood supplied by the circuit."""

from dataclasses import replace
import unittest

import numpy as np

from drillbench.studio.blood import Blood
from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.occult import DRY_LIMIT, Feed, Rig
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.wax import Face, Wax
from drillbench.studio.wax_flow import WaxFlow, WaxWound, leak_model
from drillbench.studio.wound import Lesion, Wound

OPEN = Feed()
CLOSED = Feed(irrigation=False)
UP = Boundary(tip=(0, 0, 13), irrigation=0)


def notch(*, coated=True, n=3, wax=Wax(), lesion=Lesion(49.1)):
    flow, source = (WaxFlow, WaxWound) if coated else (PressureFlow, Wound)
    f = flow(Chamber(1 / n), device="cpu", circuit=Rig())
    x, y, z = f.box.xyz
    block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
    tissue = block & (z < -1.8) & (z > -4.2)
    stock = block & ~((x < 1.5) & (x > -0.5) & (abs(y) < 1) & (z > -4))
    w = source(f, block, tissue, lesion, **({"wax": wax} if coated else {}))
    f.geometry(stock, UP, sources=w)
    return f, w, stock


def opening(f):
    # For the geometric test only. Never passed to the agent.
    i, j, k, d = np.argwhere(f.ports.numpy() == 6)[0]
    assert d == 0
    return Face((i + 1, j, k), -1)


class Flux(unittest.TestCase):
    def test_thresholds_are_for_all_open_faces_at_zero_pressure(self):
        p = Lesion(49.1)
        area = DRY_LIMIT / (p.k * p.pressure_mmhg)
        fraction = DRY_LIMIT * p.resistance / p.pressure_mmhg
        self.assertAlmostEqual(area, 20.37, places=2)
        self.assertAlmostEqual(fraction * 100, 2.04, places=2)
        for a, r in ((area, 0), (0, fraction), (area / 2, fraction / 2)):
            self.assertAlmostEqual(sum(leak_model(p, a, r).flows(0)), DRY_LIMIT)
            self.assertGreater(sum(leak_model(p, a + 1e-4, r).flows(0)), DRY_LIMIT)
        self.assertEqual(leak_model(p, 0, 0).flows(0), (0.0, 0.0))

    def test_empty_film_is_bit_identical_through_both_valves_and_blood(self):
        f, w, _ = notch(coated=False)
        g, v, _ = notch()
        b, c = Blood(f), Blood(g)
        for feed in (OPEN, Feed(vacuum_mmhg=-40), CLOSED):
            self.assertEqual(v.model, w.model)
            a = f.drive(feed, w.model)
            x = g.drive(feed, v.model)
            self.assertEqual(a, x)
            b.advance(a.dt_s)
            c.advance(x.dt_s)
            for key in ("face", "phi", "ports", "target", "rates"):
                self.assertEqual(
                    getattr(f, key).numpy().tobytes(),
                    getattr(g, key).numpy().tobytes(),
                    key,
                )
            self.assertEqual(
                b.concentration.numpy().tobytes(), c.concentration.numpy().tobytes()
            )
        self.assertEqual(b.report(), c.report())

    def test_leak_and_local_velocity_scale_by_the_same_uncovered_area(self):
        # Choose the midpoint between the two central radial sample distances
        # of the square lumen, 2/3 mm off the press centre.
        t = (np.arange(32) - 15.5) / 96
        radius = float(np.median(np.hypot(t[:, None], t + 2 / 3)))
        f, w, stock = notch(wax=Wax(radius_mm=radius, hold_mmhg=60))
        vein = opening(f)
        i, j, k = vein.cell
        touch = Face((i, j - 2, k), -1)
        w.film.press(stock, touch, touch.center(f.box), 0.3)
        w.film.lift()
        self.assertEqual(w.film.open_fraction(vein), 0.5)
        self.assertEqual(w.model.vein_conductance, 0.05)
        self.assertEqual(w.lumen_mm2, 1 / 9)
        codes = f.ports.numpy()
        blood = Blood(f)
        r = f.drive(OPEN, w.model)
        blood.advance(r.dt_s)
        self.assertAlmostEqual(
            blood.report().released_ml, r.blood * r.dt_s / 60, delta=1e-10
        )
        self.assertAlmostEqual(r.vein, 0.05 * (49.1 - r.pressure_mmhg))
        q = f.face.numpy().astype(float) * (0.06 * f.box.pitch**2)
        self.assertEqual(q[touch.port], 0)
        self.assertAlmostEqual(-q[vein.port], r.vein, delta=2e-7)
        # Check both signs and all three orientations independently.
        heads = 49.1 - r.pressure_mmhg
        wall = 0.0
        signs = set()
        for a, b, c, d in np.argwhere(abs(codes) == 5):
            v = codes[a, b, c, d]
            signs.add(int(np.sign(v)))
            cell = [a, b, c]
            if v > 0:
                cell[d] += 1
            face = Face(tuple(cell), -int(np.sign(v)) * (d + 1))
            self.assertEqual(face.port, (a, b, c, d))
            area = w.film.open_fraction(face) * f.box.pitch**2
            wall += area
            self.assertAlmostEqual(
                -np.sign(v) * q[a, b, c, d], heads * w.lesion.k * area, delta=5e-10
            )
        self.assertEqual(signs, {-1, 1})
        self.assertAlmostEqual(r.wall, heads * w.lesion.k * wall)
        self.assertLess(f.check().relative, 1e-6)
        self.assertEqual(f.check().wall_leak, 0)

    def test_probing_a_seal_does_not_break_it_but_a_real_release_does(self):
        f, w, stock = notch()
        vein = opening(f)
        bare = w.model
        w.film.press(stock, vein, vein.center(f.box), 0.3)
        w.film.lift()
        self.assertEqual(f.drive(OPEN, w.model).vein, 0)
        self.assertEqual(w.latent_ml_min, sum(bare.flows(0)))
        self.assertEqual(w.model.vein_conductance, 0)
        self.assertEqual(w.film.open_fraction(vein), 0)
        # This step crosses the threshold. Record the leak on this step.
        f.pressure = 9.101
        r = f.drive(CLOSED, w.model)
        self.assertLess(r.pressure_mmhg, 9.1)
        self.assertGreater(r.vein, 0)
        self.assertAlmostEqual(f.check().vein, r.vein, delta=5e-7)
        self.assertEqual(w.film.volume_mm3, 0)
        self.assertEqual(w.model, bare)
        f.pressure = 30
        self.assertGreater(f.drive(OPEN, w.model).vein, 0)

    def test_occlusion_preserves_but_cutting_discards_the_seal(self):
        f, w, s = notch(wax=Wax(hold_mmhg=60))
        vein = opening(f)
        w.film.press(s, vein, vein.center(f.box), 0.3)
        w.film.lift()
        f.geometry(None, replace(UP, tip=(0.75, 0, -3.15)), sources=w)
        self.assertFalse(w.lumen)
        self.assertEqual(w.model.vein_conductance, 0)
        f.geometry(None, UP, sources=w)
        self.assertTrue(w.lumen)
        self.assertEqual(w.model.vein_conductance, 0)
        s[vein.cell] = False
        f.geometry(s, UP, sources=w)
        self.assertEqual(w.film.open_fraction(vein), 1)
        self.assertAlmostEqual(f.drive(OPEN, w.model).vein, f.check().vein, delta=2e-7)
        self.assertGreater(f.check().vein, 0)

    def test_closing_one_of_four_channel_faces_does_not_redirect_its_flow(self):
        f, w, s = notch(n=6, wax=Wax(hold_mmhg=60, radius_mm=0.5))
        self.assertEqual(f.areas[6], 4)
        vein = opening(f)
        x, y, z = vein.cell
        touch = Face((x, y - 2, z), -1)
        w.film.press(s, touch, touch.center(f.box), 0.3)
        w.film.lift()
        ports = f.ports.numpy()
        mask = ports == 6
        fractions = np.array(
            [
                w.film.open_fraction(Face((a + 1, b, c), -1))
                for a, b, c, d in np.argwhere(mask)
            ]
        )
        self.assertEqual(fractions.min(), 0)
        self.assertTrue(0 < fractions.max() < 1)
        self.assertAlmostEqual(w.model.vein_conductance, fractions.mean() / 10)
        r = f.drive(OPEN, w.model)
        expected = (49.1 - r.pressure_mmhg) * fractions / (4 * 10)
        np.testing.assert_allclose(
            -f.face.numpy()[mask] * (0.06 * f.box.pitch**2),
            expected,
            rtol=2e-6,
            atol=1e-10,
        )
        self.assertLess(f.check().relative, 1e-6)

    def test_a_miss_and_a_large_wall_can_both_defeat_hemostasis(self):
        f, w, _ = notch(wax=Wax(hold_mmhg=60))
        x, y, z = f.box.xyz
        block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
        s = block & ~((x < 1.5) & (x > -2.5) & (abs(y) < 2) & (z > -5))
        f.geometry(s, UP, sources=w)
        vein = opening(f)
        i, j, k = vein.cell
        miss = Face((i, j + 4, k), -1)
        w.film.press(s, miss, miss.center(f.box), 0.3)
        w.film.lift()
        self.assertEqual(w.model.vein_conductance, 0.1)
        self.assertGreater(w.latent_ml_min, 4.91)
        w.film.press(s, vein, vein.center(f.box), 0.3)
        w.film.lift()
        self.assertEqual(w.model.vein_conductance, 0.0)
        self.assertGreater(w.latent_ml_min, DRY_LIMIT)
        r = f.drive(OPEN, w.model)
        self.assertEqual(r.vein, 0)
        self.assertGreater(r.wall, 0)
        self.assertAlmostEqual(f.check().wall, r.wall, delta=5e-8)

    def test_an_inactive_coating_cannot_override_a_real_source(self):
        f, w, stock = notch()
        x, y, z = opening(f).cell
        # The cortical lip above the excised region is outside both sources.
        touch = Face((x, y, z + 9), -1)
        before = w.model
        w.film.press(stock, touch, touch.center(f.box), 0.3)
        w.film.lift()
        self.assertEqual(w.model, before)
        self.assertEqual(w.latent_ml_min, sum(before.flows(0)))
        with self.assertRaises(ValueError):
            f.drive(OPEN, replace(before, vein_conductance=0))
