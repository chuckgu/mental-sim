"""The sac in three dimensions, the punch under the ligament and the band."""

from copy import copy
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import solve
from scipy.spatial import ConvexHull

from drillbench.studio.rongeur import Band, Opening, taut
from drillbench.studio.sac import Sac, Section
from drillbench.studio.tube import FLOAT, Sac3, Tube
from scripts.research import rongeur_figure, rongeur_study

ROOT = Path(__file__).resolve().parents[1]
COARSE = dict(long_mm=8.0, around_mm=1.2, area_mm2=60.0, bed_mm=3.1, wet_mm=20.0)


def whole(s, k):
    """The full matrix of second derivatives from its stored band."""
    n = s.x.size
    a = k.reshape(s.band + 1, n, order="F")
    full = np.zeros((n, n))
    for q in range(s.band + 1):
        full[np.arange(q, n), np.arange(n - q)] = a[q, : n - q]
    far = np.tile(s.far, s.m - 2)
    i = np.arange(n - 2 * s.size)
    full[i + 2 * s.size, i] += far
    return full + np.tril(full, -1).T


def pushed(below=0.5):
    """A small sac with a tight band and the footplate against both."""
    s = Opening(Tube(**COARSE, roots=0), 1, edge_mm=-1.0, bands=(Band(long_mm=0.9),))
    s.settle(-15.0).enter(0.0, below)
    return s.move(1.5, s.shape.roof - below)


class Derivatives(unittest.TestCase):
    def check(self, s, x, head, second=True):
        d, h = np.random.default_rng(3).normal(size=x.size), 1e-6
        (e1, g1, _), (e0, g0, _) = (s.energy(x + k * h * d, head) for k in (1, -1))
        _, g, k = s.energy(x, head, True)
        self.assertAlmostEqual(g @ d, (e1 - e0) / (2 * h), delta=1e-7)
        if second:
            turned = (g1 - g0) / (2 * h)
            np.testing.assert_allclose(whole(s, k) @ d, turned, atol=2e-6)

    def test_of_the_sac(self):
        """How the direction of a contact turns is left out of the second one."""
        for roots in (0, 6):
            s = Sac3(Tube(**COARSE, roots=roots), 1)
            x = s.x + 0.003 * np.random.default_rng(0).normal(size=s.x.size)
            for head in (-15.0, 12.0):
                self.check(s, x, head, second=not roots)

    def test_with_the_punch_and_a_tight_band(self):
        for below in (0.5, -0.3):
            s = pushed(below)
            self.assertTrue(list(s._pulls(s.wall)))
            self.assertTrue(any(len(m[0]) for m in s._metal(s.wall[..., :2])))
            x = s.x + 1e-4 * np.random.default_rng(0).normal(size=s.x.size)
            self.check(s, x, -15.0)

    def test_load_is_what_the_energy_says(self):
        h = 1e-6
        for below in (0.5, -0.3):
            s = pushed(below)

            def energy(across, up):
                q = copy(s)
                row, tip, top = s.at
                q.at = row, tip + across, top + up
                return q.energy(s.x, -15.0)[0]

            across = (energy(-h, 0) - energy(h, 0)) / (2 * h)
            up = (energy(0, -h) - energy(0, h)) / (2 * h)
            np.testing.assert_allclose(s.load - [0, s.lid], (across, up), atol=1e-6)
            self.assertLess(s.load[0], -0.05)

    def test_a_fold_lifts_the_ligament(self):
        """Nodes on the footplate: what they carry the footplate no longer does."""
        s = pushed(-0.3)
        s.strings = []
        self.assertGreater(s.lid, 0.1)
        row = s.slices_of(0.0)
        at = s.node[row][:, [-1, 0, 1]] + 1
        s.x[at] = s.shape.roof + 0.3 + 0.2  # the wall lies 0.1 mm above its face
        rise = s._lifted(s.wall[..., :2])[0]
        self.assertGreater(rise[row].min(), 0.3 + 0.2)
        self.assertEqual(s.lid, 0.0)

    def test_step_is_the_exact_one(self):
        s = Sac3(Tube(**COARSE, roots=4), 1).settle(-15.0)
        x = s.x + 1e-3 * np.random.default_rng(0).normal(size=s.x.size)
        _, g, k = s.energy(x, -15.0, True)
        full = whole(s, k)
        for drag in (1e-1, 1e-2):
            want = solve(full + drag * np.eye(len(full)), -g, assume_a="sym")
            got = s._step(k, g, drag)
            self.assertLess(np.abs(got - want).max(), 0.1 * np.abs(want).max())
        s.tangent = k
        self.assertEqual(s._valley(), np.linalg.eigvalsh(full)[0] > -FLOAT)
        down = k.reshape(s.band + 1, -1, order="F").copy()
        down[0] -= 1.0
        self.assertIsNone(s._step(down.ravel(order="F"), g, 1e-6))


class Shape(unittest.TestCase):
    def test_slices_that_are_all_alike_are_the_plane_sac(self):
        """One millimetre of it, with the same wall and no length to speak of."""
        flat = Sac(Section(area_mm2=60.0, roots=0, bed_mm=3.1), 1)
        s = Sac3(Tube(area_mm2=60.0, roots=0, bed_mm=3.1, uneven_mm=0), 1)
        s.settle(-15.0)
        flat.settle(-15.0)
        self.assertAlmostEqual(s.areas[s.m // 2], flat.area, delta=0.4)

    def test_it_falls_in_only_where_the_water_presses(self):
        shape = dict(COARSE, long_mm=40.0, along_mm=2.0, around_mm=1.0)
        s = Sac3(Tube(**shape, roots=0), 1)
        s.settle(-15.0)
        full = s.areas.copy()
        self.assertLess(np.ptp(full), 0.02 * full.mean())
        s.settle(15.0)
        self.assertLess(s.areas[s.m // 2], 0.6 * full.mean())
        self.assertGreater(s.areas[0], 0.85 * full.mean())


class String(unittest.TestCase):
    def test_shortest_way_round_the_tip(self):
        """Against the convex hull of its ends and of the round corners."""
        r, turn = 0.4, np.linspace(0, 2 * np.pi, 8001)
        ring = r * np.c_[np.cos(turn), np.sin(turn)]
        random, bent = np.random.default_rng(0), 0
        for _ in range(400):
            tip, top = random.uniform(-2, 4), -random.uniform(0, 1)
            corners = np.array([[tip - r, top - r], [tip - r, top - 2 + r]])
            hook = np.array([random.uniform(-1, 1), 0.0])
            end = np.array([random.uniform(-3, 5), random.uniform(-5, -0.2)])
            apart = min(np.hypot(*(p - q)) for p in (hook, end) for q in corners)
            inside = end[0] < tip + 0.02 and end[1] > top - 2
            if apart < 1.02 * r or inside:
                continue
            long = taut(hook, end, corners, r)[0]
            points = np.vstack([hook, end, *(c + ring for c in corners)])
            hull = points[ConvexHull(points).vertices]
            ends = [np.flatnonzero((hull == p).all(1)) for p in (end, hook)]
            if not all(map(len, ends)):
                continue
            i, j = (int(k[0]) for k in ends)
            k = np.arange(i, j + 1 if j > i else j + 1 + len(hull)) % len(hull)
            want = np.hypot(*np.diff(hull[k], axis=0).T).sum()
            self.assertAlmostEqual(long, want, delta=1e-4)
            bent += long > np.hypot(*(end - hook)) + 1e-6
        self.assertGreater(bent, 50)


class Bite(unittest.TestCase):
    def test_the_jaws_take_ligament_and_band(self):
        s = pushed()
        before = s.cut.copy()
        self.assertEqual(len(s.hooked()), 1)
        taken = s.close()
        self.assertEqual(len(taken), 1)
        self.assertEqual(s.hooked(), [])
        here = s.slices_of(0.0)
        np.testing.assert_allclose(s.cut[here], 1.0)
        rest = np.setdiff1d(np.arange(s.m), here)
        np.testing.assert_array_equal(s.cut[rest], before[rest])
        self.assertEqual(s.pull, 0.0)

    def test_a_weak_band_snaps(self):
        s = pushed()
        self.assertEqual(s.snap(), [])
        pull = s.pull
        self.assertGreater(pull, 0.05)
        i, b = s.strings[0]
        s.strings = [(i, Band(long_mm=b.long_mm, strong=0.9 * pull))]
        self.assertEqual(len(s.snap()), 1)
        self.assertEqual(s.tension, 0.0)

    def test_the_shaft_stops_at_the_cut_edge(self):
        s = pushed()
        self.assertEqual(s.limit(0.0), -1.0 + s.punch.bite_mm + s.punch.rim_mm)


class Slides(unittest.TestCase):
    """What was published, and one slide of it once more."""

    @classmethod
    def setUpClass(cls):
        path = ROOT / "benchmarks" / "rongeur.json"
        cls.body = json.loads(path.read_text())
        cls.slides = {(b["name"], b["state"], b["seed"]): b for b in cls.body["slides"]}

    def test_tables_follow_from_the_slides(self):
        bodies = self.body["slides"]
        self.assertEqual(len(bodies), len(list(rongeur_study.jobs())))
        for name, facts in rongeur_study.facts(bodies).items():
            self.assertEqual(facts, self.body[name])
        quiet = self.body["quiet"]
        self.assertEqual(quiet["low/never"]["dura"], 0)
        self.assertGreater(
            quiet["high/gone"]["dura"], 0.5 * quiet["high/gone"]["places"]
        )

    def test_the_document_and_the_figure_show_them(self):
        text = (ROOT / "docs/product/research/BAND.md").read_text()
        for line in rongeur_study.markdown(self.body).splitlines():
            self.assertIn(line, text)
        figure = ROOT / "docs/product/research/images/rongeur.svg"
        drawn = rongeur_figure.drawing(self.body["slides"])
        self.assertEqual(figure.read_text(), drawn)

    def test_force_comes_before_the_dura_when_the_water_is_off(self):
        """The published slide again, and every line of it."""
        name, state, seed, change = next(rongeur_study.jobs())[:4]
        self.assertEqual((name, state, seed, change), ("base", "low", 1, {}))
        s = rongeur_study.rested(state, seed)
        got = np.array(rongeur_study.slide(s, 0.0, -1.5, 0.5), float)
        runs = self.slides["base", "low", 1]["runs"]
        want = next(r["lines"] for r in runs if (r["edge"], r["below"]) == (-1.5, 0.5))
        want = np.array(want, float)
        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(got[:, 1], want[:, 1], atol=15)
        np.testing.assert_allclose(got[:, 4], want[:, 4], atol=0.1)
        felt = rongeur_study.first(got, rongeur_study.ACROSS, 150)
        dura = rongeur_study.first(got, rongeur_study.DURA, rongeur_study.BITTEN_MM)
        self.assertLess(felt + 0.8, dura)


if __name__ == "__main__":
    unittest.main()
