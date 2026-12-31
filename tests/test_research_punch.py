import json
from pathlib import Path
import unittest

import numpy as np

from drillbench.studio.punch import Punch, Site, outside
from drillbench.studio.sac import Section
from scripts.research import punch_study as study

ROOT = Path(__file__).resolve().parents[1]
THICK = dict(wall_mm=0.3)  # fewer nodes, so quicker


class Box(unittest.TestCase):
    def test_distance_and_direction(self):
        points = np.array([[0.0, 3.0], [4.0, 0.5], [3.0, 2.0], [0.0, 0.8]])
        d, u, bend = outside(points, (-2.0, -1.0), (2.0, 1.0), 0.5)
        corner = np.hypot(1.5, 1.5)
        np.testing.assert_allclose(d, [2.0, 2.0, corner - 0.5, -0.2], atol=1e-12)
        up, aside = (0, 1), (1, 0)
        np.testing.assert_allclose(
            u, [up, aside, np.array([1.5, 1.5]) / corner, up], atol=1e-12
        )
        np.testing.assert_allclose(bend, [0, 0, 1 / corner, 0], atol=1e-12)

    def test_shaft_stands_behind_the_bite(self):
        plate, shaft = Punch().boxes(5.0, 10.0)
        self.assertEqual(plate[1], (5.0, 10.0))
        self.assertAlmostEqual(shaft[1][0], 5.0 - 0.5 - 3.0)
        self.assertGreater(shaft[1][1], 30.0)


class Bite(unittest.TestCase):
    def test_derivatives_with_the_punch_and_the_band(self):
        s = Site(
            Section(fine=0.5, roots=6, area_mm2=60.0, slack_mm=0.5), 2, edge_mm=-2.0
        )
        s.settle(5.0).reach(0.5)
        self.assertGreater(s.jaws["band"], 0)
        self.assertGreater(np.abs(s.push).max(), 1e-3)
        random = np.random.default_rng(1)
        x = s.x + 0.05 * random.normal(size=s.x.size)
        d, h = random.normal(size=x.size), 1.0e-6
        for head in (-10.0, 12.0):
            (e1, g1), (e0, g0) = (s.energy(x + k * h * d, head) for k in (1, -1))
            _, g = s.energy(x, head)
            k = s.tangent(x, head)
            self.assertAlmostEqual(g @ d, (e1 - e0) / (2 * h), delta=1e-7)
            np.testing.assert_allclose(k @ d, (g1 - g0) / (2 * h), atol=1e-6)
            np.testing.assert_allclose(k, k.T, atol=1e-13)

    def test_a_band_brings_the_dura_into_the_jaws(self):
        """Across the midline. Cut the band and the same bite takes no dura."""
        s = Site(Section(**THICK), 1, edge_mm=-20.0).settle(-15.0)
        for head in study.HIGH:
            s.settle(head)
        whole, s_ = study.bite(s, -0.5, 0.5, Punch())
        self.assertGreater(whole[2], 1.0)
        for box in s_.tool:  # the middle of the wall stays out of the metal
            self.assertGreater(outside(s_.wall, *box)[0].min(), 0.05)
        aside, _ = study.bite(s, -6.0, 0.5, Punch())
        self.assertEqual(aside[2], 0.0)
        cut, _ = study.bite(s.free().settle(s.head_cm), -0.5, 0.5, Punch())
        self.assertEqual(cut[2], 0.0)


class Document(unittest.TestCase):
    def test_tables_are_those_of_the_numbers(self):
        body = json.loads((ROOT / "benchmarks/punch.json").read_text())
        text = (ROOT / "docs/product/research/PUNCH.md").read_text()
        for line in study.markdown(body).splitlines():
            if line.startswith("|") and not line.startswith("|---"):
                self.assertIn(line, text)
        self.assertEqual({c["n"] for c in body["table"].values()}, {len(study.SEEDS)})


if __name__ == "__main__":
    unittest.main()
