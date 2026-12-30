"""Full tetrahedral checks of the three-component surface reduction."""

from unittest import TestCase

import numpy as np

from drillbench.studio.tissue_fixture import specimen
from scripts.research.indentation import Elastic
from scripts.research.static_traction import Solid
from scripts.research.tissue_mesh import volume


class SurfaceTest(TestCase):
    @classmethod
    def setUpClass(cls):
        from drillbench.studio.vector_surface import Surface

        cls.tissue = specimen("nerve")
        cls.mesh = volume(cls.tissue)
        cls.full = Solid(cls.mesh, Elastic())
        cls.k = cls.full.tangent(cls.full.points)
        cls.s = Surface(cls.tissue, cls.full, cls.mesh.density_kg_m3)

    def test_all_free_upper_nodes_and_work(self):
        from drillbench.studio.mouth_patch import upper_faces

        s = self.s
        top = np.unique(upper_faces(self.tissue))
        np.testing.assert_array_equal(s.nodes, top[~self.tissue.fixed[top]])
        self.assertEqual(len(s.nodes), 138)
        eye = np.eye(3 * len(s.nodes))
        np.testing.assert_array_equal(
            s.basis[3 * s.nodes[:, None] + np.arange(3)].reshape(eye.shape), eye
        )
        np.testing.assert_array_equal(s.basis[np.repeat(self.full.fixed, 3)], 0)
        np.testing.assert_allclose(
            s.stiff_n_mm, s.basis.T @ (self.k @ s.basis), atol=1e-12
        )
        np.linalg.cholesky(s.stiff_n_mm)
        np.linalg.cholesky(s.mass_kg)
        v = np.cos(np.arange(len(eye)) * 0.27)
        u = (s.basis @ v).reshape(-1, 3)
        m = np.sum(
            np.square(u[self.full.cells]).sum(axis=2).mean(axis=1) * self.full.volume
        )
        self.assertAlmostEqual(
            v @ s.mass_kg @ v, self.mesh.density_kg_m3 * 1e-9 * m, delta=1e-18
        )

    def test_multiple_independent_loads_match_direct_solution(self):
        from scipy.sparse.linalg import spsolve

        s = self.s
        loads = np.zeros((len(s.nodes), 3))
        loads[[7, 92, 133]] = [[1, -2, 3], [2, 1, -1], [5, -5, 0]]
        loads *= 1e-4
        u = s.solve(loads)
        free = self.full.free
        rhs = np.zeros_like(self.full.points)
        rhs[s.nodes] = loads
        ref = spsolve(self.k[free, :][:, free], rhs.ravel()[free])
        np.testing.assert_allclose(u.ravel()[free], ref, atol=1e-11)
        self.assertGreater(np.max(np.abs(u[:, 1])), 1e-4)
        with self.assertRaises(ValueError):
            s.solve(loads[:, 2])
        with self.assertRaises(ValueError):
            s.solve(loads * np.nan)

    def test_eccentric_disk_handles_missing_area_vector_and_duality(self):
        from drillbench.studio.vector_surface import Grip

        s = self.s
        p = Grip(s, (0.85, 1.25), 0.7)
        self.assertTrue(0 < p.area_mm2 < np.pi * 0.7**2)
        self.assertAlmostEqual(p.weights.sum(), 1)
        target = np.array([0.014, -0.003, -0.001])
        f, u = p.impose(target)
        np.testing.assert_allclose(p.weights @ u, target, atol=1e-12)
        np.testing.assert_allclose(s.solve(p.weights[s.nodes, None] * f), u, atol=1e-12)
        np.testing.assert_allclose(p.compliance_mm_n, p.compliance_mm_n.T, atol=1e-12)
        self.assertAlmostEqual(f @ target, u.ravel() @ self.k @ u.ravel(), delta=1e-13)
        self.assertGreater(f @ target, 0)
        with self.assertRaises(ValueError):
            Grip(s, (25, 20), 0.7)
        with self.assertRaises(ValueError):
            Grip(s, (0, 0), 0)
        with self.assertRaises(ValueError):
            p.impose((np.nan, 0, 0))

    def test_dural_wall_is_interior_and_moves_with_the_surface(self):
        from drillbench.studio.vector_surface import Surface, Grip

        t = specimen("dura")
        mesh = volume(t)
        solid = Solid(mesh, Elastic())
        s = Surface(t, solid, mesh.density_kg_m3)
        self.assertEqual(len(s.nodes), 260)
        g = Grip(s, (1.10, 1.25), 0.70)
        self.assertFalse(g.weights[len(t.rest) :].any())
        force, dx = g.impose((0.0, 0.0, 0.01))
        self.assertGreater(np.max(np.abs(dx[len(t.rest) :])), 1e-5)
        residual = (solid.tangent(solid.points) @ dx.ravel()).reshape(
            dx.shape
        ) - g.weights[:, None] * force
        self.assertLess(np.linalg.norm(residual[~solid.fixed]), 1e-10)
