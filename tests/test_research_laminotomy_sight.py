import json
import math
from pathlib import Path
import unittest

import numpy as np

from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.laminotomy import PLAN
from scripts.research import laminotomy_laminae as laminae
from scripts.research import laminotomy_sight as sight
from scripts.research.laminotomy_policy import ACROSS, ALONG, B

DEEP = 6.0
TRIED = "way", "lens", "see_mm2"
AWAY = 0.0, 0.0, 15.0


class Seeing(unittest.TestCase):
    """Holes cut straight through a flat plate, so that geometry tells what is seen."""

    def setUp(self):
        self.bone = laminae.Bone(laminae.Place("flat", DEEP, 0.0, 0.0), 0.0, 0.0)
        self.world = self.bone.machine.world
        x, y = (a - t for a, t in zip(self.world.grid.axes, TOP[:2]))
        x, y = np.meshgrid(x, y, indexing="ij")
        self.along = x * ALONG[0] + y * ALONG[1]
        self.across = x * ACROSS[0] + y * ACROSS[1]

    def seen(self, lens, tip=AWAY, **more):
        self.world.drive.tip[:] = TOP + tip
        eye = sight.Lens(self.world, self.bone.sample, sight.LENS[lens])
        return eye(**more)

    def cut(self, where, down_to=-20.0):
        z = self.world.grid.axes[2] - TOP[2]
        self.world.grid.wear[where[:, :, None] & (z > down_to)] = 1.0

    def test_the_near_edge_of_a_slot_hides_the_near_floor(self):
        self.cut((abs(self.along) < 3.2) & (abs(self.across) < 1.7))
        hidden = DEEP * math.hypot(*sight.TAIL[:2]) / (sight.TAIL[2] + DEEP)
        for lens in sight.LENS:
            self.assertAlmostEqual(self.seen(lens), 3.4 * (6.4 - hidden), delta=1.0)

    def test_a_closed_floor_shows_nothing(self):
        self.cut((abs(self.along) < 3.2) & (abs(self.across) < 1.7), 1.0 - DEEP)
        self.assertEqual(self.seen("tail"), 0.0)

    def test_only_the_far_end_is_seen(self):
        slot = (abs(self.along) < 3.2) & (abs(self.across) < 1.7)
        self.cut(slot, 0.7 - DEEP)
        self.cut(slot & (self.along > 1.2))
        self.assertGreater(self.seen("tail"), 5.0)
        self.assertEqual(self.seen("head"), 0.0)

    def test_the_burr_hides_the_hole_that_it_makes(self):
        slot = (abs(self.along) < 3.2) & (abs(self.across) < 1.7)
        self.cut(slot, 0.7 - DEEP)
        self.cut(np.hypot(self.along - 1.5, self.across) < 1.0)
        there = (*B, RADIUS - DEEP)
        self.assertGreater(self.seen("tail"), 2.0)
        self.assertEqual(self.seen("tail", there), 0.0)
        self.assertEqual(self.seen("tail", there, tool=False), self.seen("tail"))


class Saved(unittest.TestCase):
    def test_every_way_of_looking_met_every_lamina(self):
        for split in laminae.TRIED:
            data = json.loads(sight.saved(split).read_text())
            self.assertEqual(data["format"], sight.FORMAT)
            self.assertEqual(data["source"], laminae.source(split).name)
            key = [
                (r["site"], tuple(map(r.get, TRIED)), r["breath_mm"], r["at"])
                for r in data["rows"]
            ]
            self.assertEqual(len(set(key)), len(key))
            every = {
                (p.site, tried, breath, at)
                for p in laminae.places(split)
                for tried in sight.TRIED
                for breath in sight.BREATHS
                for at in laminae.PHASES
            }
            self.assertEqual(set(key), every)

    def test_they_end_with_the_same_wide_opening(self):
        for split in laminae.TRIED:
            for r in sight.load(split):
                self.assertGreaterEqual(r["opened_mm2"], PLAN.need_mm2, r)

    def test_the_document_shows_this_table(self):
        text = Path("docs/product/research/TILT.md").read_text()
        self.assertIn(sight.table(*map(sight.load, laminae.TRIED)), text)


if __name__ == "__main__":
    unittest.main()
