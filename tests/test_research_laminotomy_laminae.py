import json
from pathlib import Path
import unittest

import numpy as np

from drillbench.studio.lamina import RADIUS
from scripts.research import laminotomy_laminae as laminae
from scripts.research.laminotomy_policy import A, ACROSS, ALONG, B


class Shapes(unittest.TestCase):
    def test_the_tool_is_square_to_the_outer_face(self):
        for place in laminae.places():
            wedge = place.sample()
            outer, inner = wedge.normals
            np.testing.assert_allclose(outer, (0.0, 0.0, 1.0), atol=1.0e-12)
            # The angles come back when the inner face is measured across and along.
            slope = -inner[:2] / inner[2]
            for axis, sign, angle in zip((ACROSS, ALONG), (-1, 1), place.angles()):
                found = np.degrees(np.arctan(slope @ axis[:2]))
                self.assertAlmostEqual(found, sign * angle, places=6)

    def test_all_development_laminae_are_there(self):
        found = laminae.places()
        self.assertEqual(len(found), 14)
        thick = [p.thickness_mm for p in found]
        self.assertTrue(6.8 < min(thick) and max(thick) < 11.1, thick)

    def lowest(self, place, way, depth):
        """How far the burr is beyond the inner face at five points of a layer."""
        act = laminae.Shaped(None, place, way)
        act.surface, beyond = 0.0, []
        wedge = place.sample()
        for xy in np.linspace(A, B, 5):
            low = wedge.heights(xy[0], xy[1])[1]
            height = act.lay(xy, depth) - low
            beyond.append(RADIUS - height * wedge.normals[1, 2])
        return np.array(beyond)

    def test_tilted_layers_lie_along_the_inner_face(self):
        for place in laminae.places():
            beyond = self.lowest(place, "tilted", place.thickness_mm)
            np.testing.assert_allclose(beyond, 0.0, atol=1.0e-9)
            level = self.lowest(place, "level", place.thickness_mm)
            tilt = abs(np.tan(np.radians(place.along_deg)))
            steep = place.sample().normals[1, 2]
            self.assertAlmostEqual(np.ptp(level), 3.0 * tilt * steep, places=6)

    def test_early_thin_layers_begin_above_the_thinnest_place(self):
        for place in laminae.places():
            act = laminae.Shaped(None, place, "early")
            beyond = self.lowest(place, "early", act.stop)
            # On a slope the side of the burr is nearer than its pole.
            steep = place.sample().normals[1, 2]
            near = RADIUS - (laminae.THIN_MM + RADIUS) * steep
            self.assertAlmostEqual(beyond.max(), near, places=9)
            self.assertLess(near, -0.55)


class Saved(unittest.TestCase):
    def test_every_run_is_there_once(self):
        times = [(0.0, laminae.PHASES[0])]
        times += [(b, at) for b in (1.1, 1.5) for at in laminae.PHASES]
        for split, ways in laminae.TRIED.items():
            data = json.loads(laminae.saved(split).read_text())
            self.assertEqual(data["format"], laminae.FORMAT)
            self.assertEqual(data["source"], laminae.source(split).name)
            rows = data["rows"]
            key = [(r["site"], r["way"], r["breath_mm"], r["at"]) for r in rows]
            self.assertEqual(len(set(key)), len(key))
            found = laminae.places(split)
            every = {(p.site, way, *t) for p in found for way in ways for t in times}
            self.assertEqual(set(key), every)

    def test_no_lamina_is_in_both_parts(self):
        a, b = ({p.site for p in laminae.places(split)} for split in laminae.TRIED)
        self.assertEqual((len(a), len(b), len(a & b)), (14, 8, 0))

    def test_the_document_shows_this_table(self):
        text = Path("docs/product/research/LAMINOTOMY-4.md").read_text()
        self.assertIn(laminae.table(*map(laminae.load, laminae.TRIED)), text)


if __name__ == "__main__":
    unittest.main()
