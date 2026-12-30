"""Constrained nonlinear equilibrium, independent of the condensed model."""

from unittest import TestCase

import numpy as np

from drillbench.studio.tissue_fixture import specimen
from scripts.research.indentation import Elastic
from scripts.research.static_traction import Solid
from scripts.research.tissue_mesh import volume


class NonlinearGrip(TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.research.vector_reference import Constraint

        cls.t = specimen("nerve")
        cls.mesh = volume(cls.t)
        cls.full = Solid(cls.mesh, Elastic())
        # Two independent material nodes, unequal shares. No surface solver.
        w = np.zeros(len(cls.mesh.fixed))
        w[[11 * 11 + 1, 12 * 11 + 2]] = [0.4, 0.6]
        cls.constraint = Constraint(cls.full, w)
        cls.w = w

    def test_kernel_has_exactly_three_fewer_free_coordinates(self):
        c = self.constraint
        self.assertEqual(
            c.kernel.shape, (self.full.points.size, len(self.full.free) - 3)
        )
        dx = (c.kernel @ np.sin(np.arange(c.kernel.shape[1]))).reshape(-1, 3)
        np.testing.assert_array_equal(dx[self.full.fixed], 0.0)
        np.testing.assert_allclose(self.w @ dx, 0.0, atol=1e-13)
        with self.assertRaises(ValueError):
            type(c)(self.full, np.zeros_like(self.w))
        with self.assertRaises(ValueError):
            type(c)(self.full, self.full.fixed / self.full.fixed.sum())
        with self.assertRaises(ValueError):
            type(c)(self.full, np.roll(self.w, 1) * 2)

    def test_force_is_work_conjugate_and_equilibrates_at_all_nodes(self):
        c = self.constraint
        x = np.array([0.14, -0.04, 0.08])
        r = c.balance(x)
        full = self.full
        _, g, j = full.energy(r.points)
        self.assertGreater(j, 0.0)
        np.testing.assert_array_equal(r.points[full.fixed], full.points[full.fixed])
        np.testing.assert_allclose(c.weights @ (r.points - full.points), x, atol=1e-10)
        self.assertLess(
            np.linalg.norm((g - c.weights[:, None] * r.force_n)[~full.fixed]), 1e-8
        )
        self.assertLess(np.linalg.norm(g[full.fixed].sum(axis=0) + r.force_n), 1e-7)
        for delta in 1e-5 * np.eye(3):
            right = c.balance(x + delta, r.points)
            left = c.balance(x - delta, r.points)
            self.assertAlmostEqual(
                (right.energy_n_mm - left.energy_n_mm) / 2,
                r.force_n @ delta,
                delta=1e-12,
            )
        with self.assertRaises(ValueError):
            c.balance(x + np.nan)
        with self.assertRaises(ValueError):
            c.balance(x, r.points + 1.0)

    def test_path_matches_a_dead_load_and_linear_limit(self):
        from scipy.sparse.linalg import spsolve

        c = self.constraint
        traj = list(c.trace((1.0, 0.0, 0.0), (1e-4, 0.05, 0.25, 0.50)))
        self.assertEqual(len(traj), 4)
        first = traj[0]
        k = self.full.tangent(self.full.points)
        idx = self.full.free
        approx = spsolve(
            k[idx, :][:, idx], (self.w[:, None] * first.force_n).ravel()[idx]
        )
        np.testing.assert_allclose(
            (first.points - self.full.points).ravel()[idx], approx, atol=2e-8
        )
        other = traj[1]
        dead, _ = self.full.balance(self.w[:, None] * other.force_n)
        np.testing.assert_allclose(other.points, dead, atol=2e-7)
        for r in traj:
            self.assertGreater(r.min_j, 0.0)
            self.assertLessEqual(r.residual_n, 1e-8)
            self.assertLessEqual(r.constraint_mm, 1e-9)
        with self.assertRaises(ValueError):
            list(c.trace((0, 0, 1), (0.1, 0.5, 0.25)))
