from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import eigvalsh

from drillbench.studio import sac
from drillbench.studio.sac import CM, Sac, Section
from scripts.research import sac_study as study


ROOT = Path(__file__).resolve().parents[1]
THICK = Section(wall_mm=0.3)  # fewer nodes, so quicker
BARE = dict(roots=0, slack_mm=None, bed_mm=0.0, gap_mm=30.0, uneven_mm=0.0)


def ring():
    """Only the wall, away from everything."""
    s = Sac(Section(**BARE))
    s.bed, s.bed_x = s.bed[:0], s.bed_x[:0]
    s.x[1::2] += 20.0
    c = s.section
    return s, c.bending / c.radius**3 / CM


class Wall(unittest.TestCase):
    def test_derivatives_of_the_energy(self):
        s = Sac(Section(fine=0.4, roots=6, area_mm2=60.0, sleeve_mm=0.0))
        random = np.random.default_rng(3)
        x = s.x + 0.08 * random.normal(size=s.x.size)
        x[: 2 * s.n : 2] *= 0.7  # press the wall onto the roots
        d, h = random.normal(size=x.size), 1.0e-6
        self.assertGreater(len(s._touching(x.reshape(-1, 2))[0]), 3)
        for head in (-10.0, 12.0):
            (e1, g1), (e0, g0) = (s.energy(x + k * h * d, head) for k in (1, -1))
            _, g = s.energy(x, head)
            k = s.tangent(x, head)
            self.assertAlmostEqual(g @ d, (e1 - e0) / (2 * h), delta=1e-7)
            np.testing.assert_allclose(k @ d, (g1 - g0) / (2 * h), atol=1e-7)
            np.testing.assert_allclose(k, k.T, atol=1e-14)

    def test_ring_buckles_at_three(self):
        s, unit = ring()
        c = s.section
        middle = s.wall.mean(axis=0)
        rigid = np.zeros((2 * s.n, 3))
        rigid[::2, 0] = rigid[1::2, 1] = 1.0
        arm = s.wall - middle
        rigid[::2, 2], rigid[1::2, 2] = -arm[:, 1], arm[:, 0]
        q, _ = np.linalg.qr(rigid)
        away = np.eye(2 * s.n) - q @ q.T

        def lowest(load):
            strain = load * unit * CM * c.radius / (c.modulus_mpa * c.wall_mm)
            x = (middle + (s.wall - middle) * (1 - strain)).ravel()
            k = away @ s.tangent(x, load * unit) @ away + q @ q.T
            return eigvalsh(k, subset_by_index=[0, 0])[0]

        self.assertGreater(lowest(2.97), 0.0)
        self.assertLess(lowest(3.03), 0.0)

    def test_opposite_walls_meet_where_theory_says(self):
        s, unit = ring()
        s.near = np.zeros_like(s.near)  # walls without thickness
        s.x[::2] *= 1.02
        for load, gap in ((5.0, None), (5.247, 0.1)):  # 0.1 mm is 1 % of load
            s.settle(load * unit)
            w = s.wall
            d = np.hypot(*(w - np.roll(w, s.n // 2, axis=0)).T).min()
            if gap is None:
                self.assertGreater(d, 0.3)
            else:
                self.assertLess(d, gap)

    def test_pressure_inside_stretches_the_wall(self):
        s, _ = ring()
        c = s.section
        s.settle(-15.0)
        expected = 15.0 * CM * c.radius / (c.modulus_mpa * c.wall_mm)
        measured = np.sqrt(s.area / c.area_mm2) - 1
        self.assertAlmostEqual(measured / expected, 1.0, delta=0.05)


class Shapes(unittest.TestCase):
    def test_a_band_turns_the_collapse_into_a_fold(self):
        s = Sac(THICK, seed=1)
        full = s.settle(-15.0).area
        s.settle(5.0)
        self.assertLess(s.area, 0.5 * full)
        self.assertGreater(s.rise, sac.FOLD_MM)
        self.assertLess(s.section.roof - s.crest[1], 0.5)  # up to the ligament
        self.assertGreater(s.section.roof - s.height(s.crest[0] + 3), 6.0)
        self.assertFalse(s.crossed)
        s.settle(-15.0)
        self.assertAlmostEqual(s.area / full, 1.0, delta=0.005)

    def test_without_a_band_the_sac_leaves_the_ligament(self):
        s = Sac(replace(THICK, slack_mm=None), seed=1)
        s.settle(0.0).settle(5.0)
        self.assertGreater(s.section.roof - s.crest[1], 3.0)
        self.assertFalse(s.crossed)
        # The roots stay inside.
        w = s.wall
        for x, z in s.cores:
            after = np.roll(w, -1, axis=0)
            k = (w[:, 1] > z) != (after[:, 1] > z)
            at = w[k, 0] + (z - w[k, 1]) / (after[k, 1] - w[k, 1]) * (
                after[k, 0] - w[k, 0]
            )
            self.assertEqual((at > x).sum() % 2, 1)

    def test_too_many_roots_are_refused(self):
        with self.assertRaises(ValueError):
            Sac(Section(area_mm2=30.0, roots=40))


class Document(unittest.TestCase):
    def test_tables_are_those_of_the_numbers(self):
        body = json.loads((ROOT / "benchmarks/sac.json").read_text())
        text = (ROOT / "docs/product/research/SAC.md").read_text()
        for line in study.markdown(body).splitlines():
            if line.startswith("|") and not line.startswith("|---"):
                self.assertIn(line, text)
        self.assertEqual({c["runs"] for c in body["conditions"].values()}, {16})


if __name__ == "__main__":
    unittest.main()
