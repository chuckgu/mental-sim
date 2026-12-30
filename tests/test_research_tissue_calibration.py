"""Calibrate only on the three training loads for each structure."""

from unittest import TestCase
from types import SimpleNamespace

import numpy as np


class Fit(TestCase):
    def test_train_partition_is_closed_and_rejects_one_held_out_sample(self):
        from scripts.research.tissue_calibration import partition
        from scripts.research.patch_reference import protocols

        rows = {k: SimpleNamespace(protocol=p) for k, p in protocols("fit").items()}
        partition(rows)
        rows["extra"] = SimpleNamespace(protocol=protocols("check")["high"])
        self.assertRaises(ValueError, partition, rows)
        del rows["extra"]
        rows["fit_1"] = SimpleNamespace(protocol=protocols("check")["fast"])
        self.assertRaises(ValueError, partition, rows)
        del rows["fit_1"]
        self.assertRaises(ValueError, partition, rows)

    def test_known_normal_mode_and_force_scale_recovered(self):
        from scripts.research.tissue_calibration import fit_mode, fit_load
        from scripts.research.patch_reference import protocols
        from drillbench.studio.spring_mode import Mode, Sphere, static
        from drillbench.studio.tissue_fixture import specimen

        p = specimen("nerve")
        phi = np.zeros_like(p.rest)
        phi[:, 2] = -(~p.fixed).astype(float)
        m = Mode(p, phi)
        k = 0.007
        sphere = Sphere(m, 2.0, 1000.0)
        refs = {}
        for key, pr in protocols("fit").items():
            depth, load = static(m, k, sphere, pr.depth_mm)
            refs[key] = SimpleNamespace(
                protocol=pr, final_mm=m.points(depth), force_n=load
            )
        est, frac = fit_mode(p, refs)
        self.assertGreater(frac, 1 - 1e-12)
        np.testing.assert_allclose(est.phi, phi, atol=1e-12)
        self.assertAlmostEqual(fit_load(est, refs), k, delta=1e-8)

    def test_kinetic_mass_units(self):
        from scripts.research.tissue_calibration import modal_mass
        from scripts.research.indentation import Fixture

        f = Fixture(
            np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]),
            np.array([[0, 1, 2, 3]]),
            np.array([True, True, True, False]),
            1000.0,
        )
        shape = np.zeros((4, 3))
        shape[3, 2] = -1
        self.assertAlmostEqual(modal_mass(f, shape), 0.25e-6, places=14)

    def test_public_calibration_loads_independently_of_newton(self):
        from drillbench.studio.spring_mode import calibrated
        from drillbench.studio.tissue_fixture import NAMES

        for name in NAMES:
            c = calibrated(name)
            s = c.start()
            self.assertEqual(s.x, 0.0)
            self.assertGreater(c.mass_kg, 0.0)
            self.assertGreater(c.n_per_unit, 0.0)
            self.assertGreater(c.legacy_n_per_unit, 0.0)
            self.assertAlmostEqual(c.mode.phi[c.mode.centre_index(2.0), 2], -1.0)
            self.assertTrue((c.mode.phi[c.mode.tissue.fixed] == 0.0).all())
            s.step(0.001, lambda x: 0.0001)
            self.assertGreater(s.x, 0.0)
            self.assertEqual(c.start().x, 0.0)
        self.assertRaises(ValueError, calibrated, "bone")
