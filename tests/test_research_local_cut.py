"""Calibrate the local law on a spherical sweep without inspection outcomes."""

from dataclasses import replace
import unittest
from math import pi

import numpy as np
from drillbench.studio.contact_law import LocalLaw, ball_contact, reaction
from drillbench.studio.grinding import segment_mm2
from scripts.research.freeze_cut import training, fit, select, CANDIDATES


class Quadrature(unittest.TestCase):
    def test_lateral_contact_area_and_removal_flux(self):
        for r, d, v in [(2, 0.2, 1 / 3), (2, 0.4, 1), (1.65, 1.65, 4), (2, 2, 0.5)]:
            patch = ball_contact(r, d, v, 40000, 4)
            self.assertAlmostEqual(float(patch.area.sum()), pi * r * d, places=10)
            self.assertAlmostEqual(
                float(patch.rate.sum()), segment_mm2(r, d) * v, places=10
            )
            self.assertTrue(np.all(patch.outward[:, 1] > 0))
            self.assertTrue(np.all(patch.outward[:, 2] < 0))
            np.testing.assert_allclose(
                patch.bite_um, patch.outward[:, 1] * 60000 * v / (4 * 40000)
            )
            np.testing.assert_allclose(
                patch.surface_m_s,
                pi * r * 40000 / 30000 * np.sqrt(1 - patch.outward[:, 0] ** 2),
            )
            np.testing.assert_allclose(
                np.sum(patch.tangent * patch.outward, axis=1), 0, atol=1e-12
            )

    def test_plunge_and_local_work(self):
        r = 1.65
        patch = ball_contact(r, r, 4.0, 40000, 4, plunge=True)
        self.assertAlmostEqual(float(patch.area.sum()), 2 * pi * r * r, places=10)
        self.assertAlmostEqual(float(patch.rate.sum()), pi * r * r * 4, places=10)
        # Constant energy, known rubbing traction, unit normal ratio.
        law = LocalLaw(4.0, 0.0, 0.0, 1.0, 0.2)
        result = reaction(patch, law)
        self.assertAlmostEqual(result.cut_w, pi * r * r * 4 * 4, places=10)
        self.assertGreater(result.rub_w, 0)
        self.assertAlmostEqual(result.drive_w, result.cut_w + result.rub_w, places=9)
        self.assertAlmostEqual(result.force_n[0], 0, places=10)
        self.assertAlmostEqual(result.force_n[1], 0, places=10)
        self.assertGreater(result.force_n[2], 0)
        self.assertAlmostEqual(
            result.torque_nm * 40000 * 2 * pi / 60, result.drive_w, places=10
        )

    def test_local_speed_and_bite_dependence(self):
        law = LocalLaw(4.0, 0.5, 0.1, 1.0, 0.2)
        args = (np.array([0.1, 0.2, 0.1]), np.array([6.0, 6.0, 9.0]))
        u, k, rub = law.fields(*args)
        self.assertGreater(u[0], u[1])
        self.assertGreater(u[2], u[0])
        self.assertTrue(np.all(rub > 0))
        self.assertTrue(np.all(k > 0))
        self.assertTrue(
            all(np.isfinite(x).all() for x in law.fields(np.zeros(4), np.zeros(4)))
        )


class Isolation(unittest.TestCase):
    def test_reject_heldout_duplicate_or_forged_conditions(self):
        rows = training()
        self.assertEqual({r.id for r in rows}, {2, 3, 4, 6, 7, 8})
        for patch in (dict(id=5), dict(split="check"), dict(id=3), dict(ft_n=9)):
            bad = (replace(rows[0], **patch),) + rows[1:]
            for func in (select, lambda a: fit(a, CANDIDATES[0])):
                with self.assertRaises(ValueError):
                    func(bad)

    def test_all_inner_predictions_are_from_other_five(self):
        import json
        from drillbench.studio.contact_law import FROZEN

        r = select(training())
        fixed = json.loads(FROZEN.read_text())
        self.assertEqual(fixed["train_ids"], [2, 3, 4, 6, 7, 8])
        self.assertEqual(r["selected"], fixed["selected"])
        for k, v in r["coefficients"].items():
            self.assertAlmostEqual(v, fixed["coefficients"][k], places=5)
        self.assertEqual(len(r["candidates"]), len(CANDIDATES))
        self.assertEqual(
            r["selected"],
            min(r["candidates"], key=lambda k: r["candidates"][k]["log_rmse"]),
        )
        for c in r["candidates"].values():
            self.assertEqual(len(c["folds"]), 6)
            for i, f in c["folds"].items():
                self.assertEqual(set(f["fit_ids"]), {2, 3, 4, 6, 7, 8} - {int(i)})
                self.assertTrue(np.isfinite(f["residual_n"]).all())
