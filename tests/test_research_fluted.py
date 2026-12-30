"""Predeclared fluted law. No PDF, tables or network needed for these tests."""

from pathlib import Path
import tempfile
import unittest
import math
import numpy as np

from drillbench.studio.contact_law import ball_contact, reaction
from drillbench.studio.fluted import FlutedLaw, FLUTED, AREA, fitted
from scripts.research.fluted import (
    forms,
    validate,
    grouping,
    dillon,
    section,
    paired_geometry,
)


class Fluted(unittest.TestCase):
    def test_bounds_and_finite_continuation(self):
        law = FlutedLaw(2.0, 0.6, 0.8)
        h = np.array([0.0, 0.001, 0.25, 0.5, 15.0, 45.0])
        u, k, shear = law.fields(h, np.ones_like(h))
        self.assertEqual(u[0], u[1])
        self.assertEqual(u[2], 2.0)
        np.testing.assert_array_equal(u[3:], u[3])
        self.assertLess(u[3], u[2])
        np.testing.assert_array_equal(k, 0.8)
        np.testing.assert_array_equal(shear, 0.0)
        for args in [(0, 0.5, 1.0), (1.0, 1.1, 0.3), (1.0, 0.5, 3.0), (1.0, -0.1, 1.0)]:
            with self.assertRaises(ValueError):
                FlutedLaw(*args)

    def test_shape_search_recovers_parameters_and_vector_resultant(self):
        pairs = [(d, f) for d in (0.6, 1.0, 1.3, 1.6) for f in (1.1, 2.1, 3.1)]
        g = np.array(pairs)
        k = 0.5
        patches = [
            ball_contact(2.5, d, v, 80000, 8, tilt_deg=20, spin=-1, order=48)
            for d, v in pairs
        ]
        models = forms(patches, k)
        self.assertEqual(set(models), {FLUTED, AREA})
        for name, recipe in [
            (FLUTED, FlutedLaw(1.2, 0.685, k)),
            (AREA, FlutedLaw(1.2, 0, k, 0.3)),
        ]:
            y = np.array([math.hypot(*reaction(p, recipe).force_n) for p in patches])
            out = validate(models[name], y, g[:, 0])
            coef = out["coefficients"]
            self.assertAlmostEqual(coef["u_ref"], 1.2, places=9)
            self.assertAlmostEqual(coef["size_exp"], recipe.size_exp, places=9)
            self.assertAlmostEqual(coef["rub_mpa"], recipe.rub_mpa, places=9)
            self.assertLess(out["omit_condition"]["mape_pct"], 1.0e-7)
            self.assertLess(out["omit_depth"]["mae_n"], 1.0e-9)
            self.assertEqual(out["omit_depth"]["folds"], 4)

    def test_grouping_keeps_all_replicates_out(self):
        d = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 4.0])
        sets = grouping(d)
        self.assertEqual(len(sets), 4)
        coverage = np.zeros(len(d), int)
        for train, excluded in sets:
            self.assertFalse(set(d[train]) & set(d[excluded]))
            self.assertEqual(len(train) + len(excluded), len(d))
            coverage[excluded] += 1
        self.assertTrue(np.all(coverage == 1))

    def test_geometry_inversion_equal_rates(self):
        for i, q in enumerate([4.1, 8.4]):
            for mode, pair in paired_geometry(i, q).items():
                self.assertEqual(len(pair), 2)
                for r, d, v in pair:
                    self.assertAlmostEqual(section(r, d) * v, q, places=10)
                self.assertEqual(
                    pair[0][1 if mode == "depth" else 2],
                    pair[1][1 if mode == "depth" else 2],
                )

    def test_local_original_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "fake.pdf"
            p.write_bytes(b"unapproved data")
            with self.assertRaises(ValueError):
                dillon(p)

    def test_locked_product_set(self):
        for k in (0.3, 0.5, 1.0, 1.5, 2.5):
            for z in (4, 8, 12):
                law = fitted(k, z)
                self.assertEqual(law.normal_ratio, k)
                self.assertEqual(law.rub_mpa, 0.0)
                self.assertGreater(law.u_ref, 0.0)
        for k, z in ((0.1, 8), (1.0, 1), (1.0, 5)):
            with self.assertRaises(ValueError):
                fitted(k, z)
