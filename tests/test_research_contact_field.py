"""Normal forces on a moving disk of tissue, from elastic contact energy."""

from unittest import TestCase
import math
import numpy as np


class Quadrature(TestCase):
    def test_samples_are_equidistributed_and_match_affine_fields(self):
        from drillbench.studio.contact_field import rule

        for n in [1, 2, 5, 12]:
            b = rule(n)
            self.assertEqual(b.shape, (n * n, 3))
            self.assertGreater(b.min(), 0.0)
            np.testing.assert_allclose(b.sum(1), 1.0)
            np.testing.assert_allclose(b.mean(0), np.full(3, 1 / 3))
        with self.assertRaises(ValueError):
            rule(0)

    def test_signed_distance_derivatives_include_ring_curvature(self):
        from drillbench.studio.contact_field import Tool

        for tool, points in (
            (Tool.ball((0.05, 0, 1.5)), [[0.0, 0.0, 0.0], [0.2, 0.1, 0.02]]),
            (
                Tool.tube((0, 0, 0)),
                [
                    [0.81, 0.01, 0.005],
                    [0.71, 0.01, 0.035],
                    [0.882, 0.002, 0.024],
                    [0.899, 0.0, 0.08],
                    [0.702, 0.0, 0.1],
                    [0.0, 0.0, -0.02],
                ],
            ),
        ):
            points = np.asarray(points)
            g, n, k = tool.field(points, True)
            for i, h in enumerate(1e-6 * np.eye(3)):
                gp, np_, _ = tool.field(points + h)
                gm, nm, _ = tool.field(points - h)
                # At the axis, the ring distance is nondifferentiable, but
                # must remain strictly positive and exert no force.
                use = g < 0
                np.testing.assert_allclose(
                    ((gp - gm) / 2e-6)[use], n[use, i], atol=1e-8
                )
                np.testing.assert_allclose(
                    ((np_ - nm) / 2e-6)[use], k[use, i, :], atol=1e-6
                )
            np.testing.assert_allclose(np.linalg.norm(n[g < 0], axis=1), 1.0)
            self.assertTrue(np.isfinite(k).all())
        self.assertGreater(g[-1], 0.60)
        self.assertAlmostEqual(g[0], -0.005)
        self.assertAlmostEqual(g[3], -0.001)
        self.assertAlmostEqual(g[4], -0.002)

    def test_pressure_integral_on_a_plane_matches_spherical_cap(self):
        from drillbench.studio.contact_field import Skin, Tool

        # For z=0 and a centre at R-d, integrate k(R-r)*z/r over
        # horizontal area. dA=2 pi r dr, giving pi k z d^2.
        from drillbench.studio.lamina import RADIUS

        p = np.array([[x, y, 0.0] for x in [-1.0, 1.0] for y in [-1.0, 1.0]])
        d = 0.12
        k = 2.0
        sphere = Tool.ball((0.0, 0.0, RADIUS - d))
        skin = Skin(p, [[0, 1, 3], [0, 2, 3]], subdivisions=96, penalty=k)
        r = skin.contact(p, sphere, tangent=True)
        self.assertGreater(r.energy_n_mm, 0.0)
        self.assertAlmostEqual(r.overlap_mm, d, delta=2e-4)
        self.assertAlmostEqual(
            r.force_n[2] / (math.pi * k * (RADIUS - d) * d**2), 1.0, delta=1e-3
        )
        np.testing.assert_allclose(r.force_n[:2], 0.0, atol=1e-12)
        np.testing.assert_allclose(r.gradient.sum(0), r.force_n, atol=1e-12)
        np.testing.assert_allclose(
            np.cross(p - sphere.point, r.gradient).sum(axis=0), 0.0, atol=1e-11
        )
        self.assertTrue(skin.clear(p, Tool.ball((0, 0, 2))))
        self.assertEqual(skin.contact(p, Tool.ball((0, 0, 2))).energy_n_mm, 0.0)

    def test_virtual_work_and_material_tangent_for_both_tools(self):
        from drillbench.studio.contact_field import Skin, Tool

        rng = np.random.default_rng(44)
        p = np.array(
            [
                [-0.2, 0.0, 0.023],
                [0.95, -0.19, 0.03],
                [0.9, 0.31, 0.031],
                [0.25, 0.44, 0.034],
            ]
        )
        skin = Skin(p, [[0, 1, 2], [0, 2, 3]], subdivisions=14)
        for t in (Tool.tube((0, 0, 0.018)), Tool.ball((0.4, -0.3, 1.6))):
            r = skin.contact(p, t, tangent=True)
            self.assertGreater(r.force_n[2], 0.0)
            v = rng.normal(size=p.shape)
            eps = 1e-7
            a, b = skin.contact(p + eps * v, t), skin.contact(p - eps * v, t)
            self.assertAlmostEqual(
                (a.energy_n_mm - b.energy_n_mm) / (2 * eps),
                float((r.gradient * v).sum()),
                delta=1e-8,
            )
            np.testing.assert_allclose(
                (a.gradient - b.gradient).ravel() / (2 * eps),
                r.tangent @ v.ravel(),
                atol=2e-7,
            )
            np.testing.assert_allclose(
                r.tangent.toarray(), r.tangent.toarray().T, atol=1e-12
            )
            h = np.array([0.35, 0.12, -0.01])
            typ = Tool.tube if t.tube_end else Tool.ball
            shifted = skin.contact(p + h, typ(t.point + h))
            np.testing.assert_allclose(shifted.force_n, r.force_n, atol=1e-12)
