from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from drillbench.studio.breath import Support
from scripts.research import laminotomy_gentle as gentle
from scripts.research import laminotomy_laminae as laminae
from scripts.research import laminotomy_levels as levels
from scripts.research import laminotomy_sight as sight


class Robots(unittest.TestCase):
    def test_on_the_firm_support_it_repeats_the_published_run(self):
        """Only the support is new."""
        old = next(
            r
            for r in laminae.load("off")
            if (r["site"], r["way"], r["at"]) == ("033-L4-R", "wary", 0.13)
        )
        place = next(p for p in laminae.places() if p.site == old["site"])
        with patch.object(gentle, "SOFT_N_MM", Support().k):
            off = old["off_deg"], old["off_mm"]
            new = gentle.attempt(place, old["way"], old["at"], off)
        self.assertEqual({k: new[k] for k in old}, old)

    def test_the_lens_follows_what_the_robot_believes(self):
        """A lamina that is thin at the head by 2 degrees, read with an error of 5."""
        place = laminae.Place("made-up", 8.0, 0.0, 2.0)
        bone = SimpleNamespace(machine=SimpleNamespace(world=None), sample=None)
        with patch.object(sight, "Lens", lambda world, sample, place: tuple(place)):
            for deg, side in ((5.0, "tail"), (0.0, "tail"), (-5.0, "head")):
                lens = gentle.Look(bone, place, (deg, 0.0)).lens
                self.assertEqual(lens, tuple(sight.LENS[side]))


class Saved(unittest.TestCase):
    def test_every_way_met_every_development_lamina(self):
        key = [
            (r["site"], r["way"], r["at"], (r["off_deg"], r["off_mm"]))
            for r in gentle.load()
        ]
        self.assertEqual(len(set(key)), len(key))
        every = {
            (p.site, way, at, off)
            for p in laminae.places()
            for way in gentle.NAMES
            for at in laminae.PHASES
            for off in laminae.WRONG
        }
        self.assertEqual(set(key), every)
        self.assertEqual({r["support_n_mm"] for r in gentle.load()}, {5.0})

    def test_two_ways_met_every_other_lamina_once(self):
        rows = gentle.load("evaluation")
        key = [
            (r["site"], r["way"], r["at"], (r["off_deg"], r["off_mm"])) for r in rows
        ]
        places = [*laminae.places("evaluation"), *levels.places()]
        every = product(
            (p.site for p in places), ("wary", "fine"), laminae.PHASES, laminae.WRONG
        )
        self.assertEqual(sorted(key), sorted(every))
        self.assertEqual(len(places), 52)
        self.assertEqual({r["support_n_mm"] for r in rows}, {5.0})

    def test_the_document_shows_these_tables_and_answers(self):
        text = Path("docs/product/research/TILT.md").read_text()
        for split in gentle.SAVED:
            self.assertIn(gentle.table(gentle.load(split)), text)
        rows = gentle.load("evaluation")
        (wary, _, fine, n, people, p), (late, _) = gentle.answers(rows)
        self.assertEqual((wary, fine, n, people, p, late), (3, 0, 416, 11, 0.25, 20))
        reached = [r for r in rows if r["first_mm"] >= 0.6]
        self.assertEqual(len({r["site"][:3] for r in reached}), 3)
        self.assertTrue(all(r["off_deg"] * r["along_deg"] > 0 for r in reached))
        self.assertEqual({r["off_mm"] for r in rows if "failed" in r}, {-0.5})


if __name__ == "__main__":
    unittest.main()
