"""Finite-strain indentation and unloading with time in seconds."""

from unittest import TestCase
import numpy as np


class Response(TestCase):
    def test_geometric_faces_belong_to_tetrahedra_and_point_towards_tool(self):
        from drillbench.studio.flexion import Body

        from collections import Counter
        from itertools import combinations

        for name, num in [("ligament", 840), ("dura", 504)]:
            b = Body(name, 6.0)
            p = b.rest[b.skin.faces]
            normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            self.assertGreater(normal[:, 2].min(), 0.0)
            self.assertEqual(len(p), num)
            sides = Counter(
                tuple(sorted(j))
                for cell in b.solid.cells
                for j in combinations(cell, 3)
            )
            self.assertTrue(all(sides[tuple(sorted(j))] == 1 for j in b.skin.faces))
            self.assertAlmostEqual(p[:, :, 2].max(), -6.0)
            self.assertTrue(np.all(b.mass > 0))
            self.assertGreater(b.omega_rad_s, 0.0)
            self.assertLess(np.linalg.norm(b.x - b.rest), 1e-12)
        with self.assertRaises(ValueError):
            Body("ligament", np.nan)

    def test_reversible_static_motion_under_multiple_contact_shapes(self):
        from drillbench.studio.flexion import Body
        from drillbench.studio.contact_field import Tool
        from drillbench.studio.lamina import RADIUS

        for name in ["ligament", "dura"]:
            b = Body(name, 6.0)
            r = b.solve(
                [
                    Tool.ball((0.0, 0.0, -6.0 + RADIUS + 0.05)),
                    Tool.tube((2.0, 0.0, -0.2)),
                ]
            )
            self.assertEqual(r.iterations, 0)
            np.testing.assert_array_equal(r.x, b.rest)
            tip = Tool.ball((0.0, 0.0, -6.0 + RADIUS - 0.24))
            r = b.solve([tip])
            np.testing.assert_array_equal(b.x, b.rest)
            self.assertGreater(r.loads[0].force_n[2], 0.0)
            self.assertLess(r.residual_n, 1e-8)
            self.assertLess(r.loads[0].overlap_mm, 0.03)
            self.assertGreater(r.min_j, 0)
            np.testing.assert_array_equal(r.x[b.solid.fixed], b.rest[b.solid.fixed])
            g = b.solid.energy(r.x)[1]
            np.testing.assert_allclose(
                g[b.solid.fixed].sum(axis=0), r.loads[0].force_n, atol=1e-7
            )
            b.accept(r)
            restored = b.solve([])
            np.testing.assert_allclose(restored.x, b.rest, atol=1e-6)
            self.assertLess(restored.potential_n_mm, 1e-10)
            with self.assertRaises(ValueError):
                b.solve([], dt=0.0)

    def test_nonlinear_dynamics_balances_work_and_dissipates_after_release(self):
        from drillbench.studio.flexion import Body
        from drillbench.studio.contact_field import Tool
        from drillbench.studio.lamina import RADIUS

        b = Body("ligament", 6.0)
        q = np.zeros_like(b.x)
        q[np.argmin(np.linalg.norm(b.rest - [0.2, 0, -6], axis=1)), 0] = 0.0001
        last = None
        for d in np.r_[
            np.linspace(0.0, 0.14, 8), np.linspace(0.14, -0.12, 8), np.repeat(-0.12, 8)
        ]:
            tool = Tool.ball((0.4, 0.3, -6.0 + RADIUS - d))
            t = b.solve([tool], dt=0.002, applied_n=q if d >= 0 else None)
            self.assertLess(t.residual_n, 1e-8)
            self.assertGreaterEqual(t.viscous_n_mm, 0.0)
            self.assertLess(abs(t.error_n_mm), 1e-9)
            if d == -0.12 and last is not None:
                self.assertLessEqual(t.total_n_mm, last + 1e-11)
            if d == -0.12:
                last = t.total_n_mm
            b.accept(t)
        self.assertGreater(np.linalg.norm(b.x - b.rest), 1e-6)
        self.assertGreater(b.peak_mm, 0.05)

    def test_approaching_lip_presses_a_ring_and_releases_withdrawn(self):
        from drillbench.studio.flexion import Body
        from drillbench.studio.contact_field import Tool

        b = Body("dura", 6.0)
        for d in np.arange(0.02, 0.20, 0.02):
            r = b.solve([Tool.tube((0.0, 0.0, -6.0 - d))], dt=0.001)
            b.accept(r)
        self.assertGreater(r.loads[0].force_n[2], 0.0)
        self.assertLess(r.loads[0].overlap_mm, 0.02)
        u = b.solve([Tool.tube((0.0, 0.0, -5.7))], dt=0.001)
        self.assertEqual(u.loads[0].area_mm2, 0.0)
        self.assertGreater(u.min_j, 0)
        with self.assertRaises(ValueError):
            b.solve([], applied_n=np.ones_like(b.x))
