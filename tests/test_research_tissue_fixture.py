"""Mesh correspondence across the isolated Newton and legacy runs."""

from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np


class FixtureGeometry(TestCase):
    def test_geometry_has_matching_fixed_nodes_and_no_interior_fractures(self):
        from drillbench.studio.tissue_fixture import specimen, NAMES
        from scripts.research.tissue_mesh import volume
        from scripts.research.indentation import Support, Elastic

        self.assertEqual(NAMES, ("dura", "nerve", "ligament", "muscle"))
        for name, n, m in zip(NAMES, (528, 275, 924, 300), (528, 0, 0, 0), strict=True):
            sheet = specimen(name)
            ref = volume(sheet)
            self.assertEqual(len(sheet.rest), n)
            self.assertEqual(len(ref.points_mm), n + m)
            self.assertTrue(np.array_equal(ref.fixed[:n], sheet.fixed))
            self.assertTrue(np.array_equal(ref.points_mm[:n], sheet.rest))
            self.assertTrue((sheet.props[:, 3] == ~sheet.fixed).all())
            self.assertEqual(sheet.edges.min(), 0)
            self.assertEqual(sheet.edges.max(), n - 1)
            self.assertGreater(len(sheet.edges), n)
            s = Support(ref.points_mm * 0.001, ref.cells, ref.fixed, Elastic())
            self.assertGreater(s.det.min(), 0.0)
            self.assertGreater(s.min_j(ref.points_mm * 0.001), 0.999)
            self.assertEqual(len(np.unique(ref.cells)), n + m)
            all_faces = np.concatenate(
                [np.delete(ref.cells, i, axis=1) for i in range(4)]
            )
            _, k = np.unique(np.sort(all_faces, axis=1), axis=0, return_counts=True)
            self.assertEqual(k.max(), 2)
            expected = {
                "nerve": 2 * 25 * 10,
                "muscle": 2 * 20 * 14,
                "dura": 4 * 22 * 24,
                "ligament": 4 * (20 * 21 + 20 + 21),
            }
            self.assertEqual(np.sum(k == 1), expected[name])
            self.assertAlmostEqual(sheet.touch_z(2.0), ref.touch_z(2.0))
            self.assertGreaterEqual(
                np.linalg.norm(sheet.rest - [0, 0, sheet.touch_z(2.0)], axis=1).min(),
                2.0 + ref.node_radius_mm - 1e-12,
            )
        self.assertRaises(ValueError, specimen, "fascia")

    def test_transferred_coordinates_and_digest_roundtrip(self):
        from drillbench.studio.tissue_fixture import specimen
        from scripts.research.tissue_mesh import export, load

        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "nerve.npz"
            digest = export(specimen("nerve"), target)
            x, check = load(target)
            self.assertEqual(digest, check)
            self.assertEqual(x.density_kg_m3, 1075.0)
            self.assertEqual(x.node_radius_mm, 0.22)
            self.assertTrue(np.array_equal(x.points_mm, specimen("nerve").rest))
            with np.load(target, allow_pickle=False) as data:
                changed = {k: v for k, v in data.items()}
            changed["fixed"][12] = not changed["fixed"][12]
            np.savez(target, **changed)
            self.assertRaises(ValueError, load, target)
