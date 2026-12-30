"""Energy, objectivity and sheet direction tests independent of tool motion."""

from unittest import TestCase

import numpy as np
from scipy.optimize import brentq


def piece(slack=0.0):
    from drillbench.studio.tetra_mesh import Fixture, Elastic
    from drillbench.studio.tetra_solid import Solid
    from drillbench.studio.dura_fibers import Reinforced

    p = np.vstack((np.zeros(3), np.eye(3)))
    base = Solid(Fixture(p, np.arange(4)[None], np.zeros(4, bool)), Elastic())
    return Reinforced(base, np.eye(3)[None, :2], slack)


def piola(sheet, F):
    dx = sheet.points @ F.T
    g = sheet.energy(dx)[1]
    return (g.T @ sheet.points) / sheet.base.volume.sum()


class Mechanics(TestCase):
    def test_free_lateral_contraction_yields_the_specified_nominal_tension(self):
        s = piece()
        for i, (g, a) in enumerate(((4.85, 22.2), (0.71, 19.84))):
            for eps in (0.005, 0.02, 0.05, 0.10):
                lam = 1 + eps

                def force(x, ax=i, stretch=lam):
                    diag = np.full(3, x)
                    diag[ax] = stretch
                    return piola(s, np.diag(diag))

                lateral = brentq(lambda x: force(x)[2, 2], 0.7, 1.0)
                p = force(lateral)
                reference = (2 * g / a) * (lam ** (a - 1) - lam ** (-a / 2 - 1))
                self.assertLess(abs(p[i, i] / reference - 1), 1.0e-6)
                p[i, i] = 0.0
                np.testing.assert_allclose(p, 0.0, atol=1.0e-10)

    def test_inactive_network_adds_neither_stress_nor_compressive_stiffness(self):
        s = piece(0.03)
        for diag in [(1.0, 1.0, 1.0), (0.91, 0.96, 0.84), (1.025, 1.03, 1.18)]:
            x = s.points * np.array(diag)
            np.testing.assert_array_equal(s.base.energy(x)[1], s.energy(x)[1])
            self.assertEqual(s.base.energy(x)[0], s.energy(x)[0])
            np.testing.assert_array_equal(
                s.base.tangent(x).toarray(), s.tangent(x).toarray()
            )
        self.assertGreater(piola(s, np.diag((1.08, 1.0, 1.0)))[0, 0], 0.20)

    def test_vanishing_tension_has_no_dead_zone_on_release(self):
        s = piece()
        for delta in (5.0e-13, 1.0e-12, 2.0e-12):
            # Without an artificial dead band, K(x) dx and g(x) agree on
            # the taut side all the way down to small reversible loads.
            x = s.points.copy()
            x[1, 0] += delta
            x[2, 1] = x[3, 2] = 1.0 - 0.45 * (
                x[1, 0] - 1.0
            )  # free sides to first order
            actual = s.energy(x)[1][1, 0]
            expected = 3.0 * 4.85 * (x[1, 0] - 1.0) / 6.0
            self.assertAlmostEqual(actual / expected, 1.0, delta=0.002)
            self.assertGreater(s.tangent(x)[3, 3], 1.0)

    def test_rotation_and_translation_leave_energy_and_resultant_unchanged(self):
        from scipy.spatial.transform import Rotation

        s = piece(0.01)
        R = Rotation.from_rotvec([0.7, -0.4, 0.2]).as_matrix()
        x = s.points * [1.05, 1.08, 0.98]
        u, g, _ = s.energy(x)
        e, f, _ = s.energy(x @ R.T + 2.3)
        self.assertAlmostEqual(e, u, places=12)
        np.testing.assert_allclose(f, g @ R.T, atol=1.0e-12)
        np.testing.assert_allclose(g.sum(axis=0), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(np.cross(x, g).sum(axis=0), 0.0, atol=1.0e-12)

    def test_energy_derivative_and_tangent_under_biaxial_shear(self):
        s = piece(0.01)
        x = s.points @ np.array(
            [[1.08, 0.12, 0.03], [0.01, 1.04, -0.07], [0.0, 0.0, 0.98]]
        )
        step = 1.0e-6 * np.random.default_rng(73).normal(size=x.shape)
        a, g, _ = s.energy(x - step)
        b, h, _ = s.energy(x + step)
        k = s.tangent(x)
        self.assertLess(
            abs(2.0 * np.sum(s.energy(x)[1] * step) / (b - a) - 1.0), 1.0e-7
        )
        np.testing.assert_allclose(k.toarray(), k.T.toarray(), atol=1.0e-11)
        np.testing.assert_allclose(
            k @ step.ravel(), 0.5 * (h - g).ravel(), rtol=1.0e-7, atol=1.0e-12
        )

    def test_tube_frame_and_body_have_no_artificial_preload(self):
        from drillbench.studio.dura_fibers import reinforce
        from drillbench.studio.flexion import Body
        from drillbench.studio.contact_field import Tool

        b = Body("dura", 6.0)
        original = b.solid
        reinforce(b, 0.0)
        self.assertIs(b.solid.base, original)
        axes = b.solid.axes
        self.assertGreater(axes[:, 0, 1].min(), 0.95)
        self.assertEqual(axes.shape, (len(original.cells), 2, 3))
        np.testing.assert_allclose(b.solid.stretches(b.rest), 1.0, atol=1.0e-14)
        self.assertEqual((b.solid.tangent(b.rest) - original.tangent(b.rest)).nnz, 0)
        r = b.solve([Tool.ball([0.0, 0.0, -4.38])], dt=0.002)
        self.assertLess(r.residual_n, 1.0e-8)
        self.assertGreater(r.loads[0].force_n[2], 0.0)
        with self.assertRaises(ValueError):
            reinforce(b, 0.0)
        with self.assertRaises(ValueError):
            reinforce(Body("ligament", 6.0), 0.0)

    def test_nonorthogonal_or_negative_slack_is_invalid(self):
        from drillbench.studio.dura_fibers import Reinforced

        with self.assertRaises(ValueError):
            piece(-0.01)
        with self.assertRaises(ValueError):
            Reinforced(
                piece().base, np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]), 0.01
            )
