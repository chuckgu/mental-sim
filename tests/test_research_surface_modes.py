"""Reduced response keeps the fitted central springs on their original coordinate."""

from unittest import TestCase
import numpy as np


class SurfaceModes(TestCase):
    def test_central_projection_mass_stiffness_and_orthogonal_shape(self):
        from drillbench.studio.surface_modes import TissueSurface

        for name in ("nerve", "dura", "muscle", "ligament"):
            s = TissueSurface(name)
            a = s.axis
            d = s.dual
            self.assertAlmostEqual(d @ a, 1.0)
            self.assertAlmostEqual(a @ s.mass @ a, s.spring.inertia, delta=1e-18)
            self.assertAlmostEqual(a @ s.damping @ a, s.spring.damping, delta=1e-13)
            np.testing.assert_allclose(s.shape @ a, 0.0, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(s.mass).min(), 0.0)
            self.assertGreater(np.linalg.eigvalsh(s.tangent).min(), 0.0)
            q = np.sin(np.arange(len(a)))
            z = q - a * (q @ d)
            self.assertAlmostEqual(z @ d, 0.0)
            np.testing.assert_allclose(s.restoring(z), s.shape @ z, atol=1e-12)
            for x in (-0.25, 0.0, 0.12, 0.40):
                y = x * a
                target = s.spring.scale * s.spring.mode.generalized(x)
                self.assertAlmostEqual(s.restoring(y) @ a, target, places=12)
                self.assertAlmostEqual(s.restoring(y) @ z, 0.0, places=12)
                r = s.equilibrium(d * target, 0.50)
                np.testing.assert_allclose(r.y, y, atol=1e-10)
                self.assertEqual(r.normal_mn, 0.0)

    def test_clearance_and_force_transfer_match_existing_geometric_limit(self):
        from drillbench.studio.surface_modes import TissueSurface

        for name in ("nerve", "ligament"):
            s = TissueSurface(name)
            original = s.mouth.follow(-s.spring.mode.phi[:, 2])
            for x in (-0.03, 0.0, 0.1):
                y = x * s.axis
                rate, w = s.loading(y, 0.15)
                target, arm = original.state(0.15, x)
                self.assertAlmostEqual(rate, target)
                self.assertAlmostEqual(w.sum(), 1.0)
                self.assertAlmostEqual(-w @ s.axis, arm)
                self.assertAlmostEqual(s.gap(y, 0.15), original.gap(0.15, x))
            rate, w = s.loading(np.zeros(len(s.axis)), 0.35)
            self.assertEqual(rate, 1.0)
            self.assertEqual(w.sum(), 0.0)

    def test_full_contact_complementarity_and_symmetric_force_difference(self):
        from drillbench.studio.surface_modes import TissueSurface

        m = TissueSurface("dura")
        y = np.zeros_like(m.axis)
        _, w = m.loading(y, 0.05)
        applied = 0.01 * w
        pulled = m.equilibrium(applied, 0.05)
        self.assertGreater(pulled.normal_mn, 1.0)
        self.assertAlmostEqual(pulled.gap_mm, 0.0, places=10)
        self.assertLess(pulled.residual_n, 1e-10)
        self.assertLess(pulled.complement_n_mm, 1e-10)
        self.assertLess(m.loading(pulled.y, 0.05)[0], 0.10)
        np.testing.assert_allclose(
            m.restoring(pulled.y) + pulled.reaction_n, applied, atol=1e-11
        )
        self.assertLess(abs(pulled.reaction_n.sum() * 1000.0 - pulled.normal_mn), 1e-10)
        self.assertRaises(ValueError, m.equilibrium, applied, -0.01)
        self.assertRaises(ValueError, m.equilibrium, applied[:-1], 0.05)
        self.assertRaises(
            ValueError, m.equilibrium, np.full_like(applied, np.nan), 0.05
        )
        self.assertRaises(ValueError, m.equilibrium, np.zeros_like(applied), np.nan)

    def test_rebuild_the_archived_tangent_and_reject_an_invalid_fixture(self):
        from drillbench.studio.surface_modes import TissueSurface, load_basis
        from scripts.research.surface_basis import condense

        m = TissueSurface("nerve")
        t = m.spring.mode.tissue
        data, _ = condense(t)
        indices, stiffness, mass = load_basis(t)
        self.assertEqual(indices.tolist(), data["nodes"])
        np.testing.assert_allclose(stiffness, data["stiff_n_mm"], rtol=1e-7, atol=1e-11)
        np.testing.assert_allclose(mass, data["mass_kg"], rtol=1e-7, atol=1e-17)
        t.rest[0, 1] += 0.02
        self.assertRaises(ValueError, load_basis, t)

    def test_all_registered_bases_support_both_contact_rules(self):
        from drillbench.studio.surface_modes import TissueSurface

        for key in ("ligament", "dura", "nerve", "muscle"):
            coarse = TissueSurface(key)
            fine = TissueSurface(key, quadrature=2)
            np.testing.assert_array_equal(coarse.nodes, fine.nodes)
            for s in (coarse, fine):
                dx = np.linspace(-0.1, 0.1, len(s.nodes))
                zero = np.zeros_like(dx)
                solved = s.equilibrium(zero, 0.12)
                self.assertAlmostEqual(solved.normal_mn, 0.0)
                self.assertAlmostEqual(solved.gap_mm, 0.12, places=11)
                q = s.equilibrium(s.tangent @ dx * 1.0e-5, 0.25)
                np.testing.assert_allclose(q.y, dx * 1.0e-5, atol=1.0e-10)
                for x in (0.001, 0.12):
                    ref = s.restoring(s.axis * x)
                    v = s.equilibrium(ref, 0.3)
                    np.testing.assert_allclose(v.y, s.axis * x, atol=1e-11)
