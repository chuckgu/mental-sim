"""A moving membrane must do exactly p dV even under horizontal translation."""

import unittest
import numpy as np
from drillbench.studio.hydraulics import MMHG_PA
from drillbench.studio.patch_pressure import Patch, ProjectionError


def grid():
    x, y = np.meshgrid(np.linspace(-2.3, 2.3, 6), np.linspace(-2.4, 2.4, 7))
    p = np.stack([x, y, 0.17 * x - 0.31 * y - 6.0], axis=-1).reshape(-1, 3)
    base = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack(
        [base[:, None] + np.array([0, 1, 7]), base[:, None] + np.array([0, 7, 6])]
    )
    return p, f


class PressureGeometry(unittest.TestCase):
    def test_resultant_and_moment_on_a_flat_and_a_tilted_surface(self):
        p, f = grid()
        x, y = 0.31, -0.22
        patch = Patch(f, (x, y))
        for a, b in [(0.0, 0.0), (0.17, -0.31)]:
            p[:, 2] = a * p[:, 0] + b * p[:, 1] - 6.0
            at = np.array([x, y, a * x + b * y - 6.0])
            state = patch.integrate(p)
            self.assertAlmostEqual(state.height_mm3, 9.0 * at[2])
            shifted = patch.integrate(p + [0.0, 0.0, 0.4])
            self.assertAlmostEqual(shifted.height_mm3 - state.height_mm3, 9.0 * 0.4)
            for pressure in [-2.0, 0.0, 1.0, 24.0]:
                expected = pressure * MMHG_PA * 1.0e-6 * 9.0 * np.array([a, b, -1.0])
                forces = state.load_n(pressure)
                np.testing.assert_allclose(forces.sum(0), expected, atol=1.0e-14)
                np.testing.assert_allclose(
                    np.cross(p, forces).sum(0), np.cross(at, expected), atol=1.0e-14
                )

    def test_patch_work_and_follower_load_tangent_at_a_curved_partial_element(self):
        p, f = grid()
        p[:, 2] += 0.07 * p[:, 0] ** 2 - 0.08 * p[:, 0] * p[:, 1]
        patch = Patch(f, (-0.134, 0.069))
        g = patch.integrate(p, tangent=True)
        dx = np.random.default_rng(901).normal(size=p.shape)
        h = 2.0e-6
        plus = patch.integrate(p + h * dx)
        minus = patch.integrate(p - h * dx)
        work = (
            -(plus.height_mm3 - minus.height_mm3) * MMHG_PA * 1.0e-6 * 8.0 / (2.0 * h)
        )
        self.assertAlmostEqual(work, (g.load_n(8.0) * dx).sum(), places=10)
        fwd = (plus.gradient - minus.gradient) / (2.0 * h)
        np.testing.assert_allclose(
            g.hessian @ dx.ravel(), fwd.ravel(), rtol=5.0e-7, atol=1.0e-8
        )
        hess = g.hessian.toarray()
        np.testing.assert_allclose(hess, hess.T, atol=2.0e-12)
        np.testing.assert_allclose(
            g.hessian @ np.tile([0.0, 0.0, 1.0], len(p)), 0.0, atol=2.0e-12
        )

    def test_reject_a_missing_folded_or_overlaid_sheet(self):
        p, f = grid()
        folded = f.copy()
        folded[14] = folded[14, ::-1]
        for faces in (np.delete(f, 14, axis=0), folded, np.vstack([f, f])):
            with self.assertRaises(ProjectionError):
                Patch(faces).integrate(p)
        with self.assertRaises(ProjectionError):
            Patch(f, (1.1, 0.0)).integrate(p)

    def test_empty_or_corrupt_patch_is_invalid(self):
        p, f = grid()
        for bad in (0.0, np.nan, -0.1):
            with self.assertRaises(ValueError):
                Patch(f, side_mm=bad)
        with self.assertRaises(ValueError):
            Patch(f).integrate(p * np.nan)
        with self.assertRaises(ValueError):
            Patch(f).integrate(p).load_n(np.inf)

    def test_extrema_use_intersections_at_the_patch_edge_including_partial_faces(self):
        p, f = grid()
        patch = Patch(f, (0.31, -0.22))
        low, high = patch.heights(p)
        self.assertAlmostEqual(low, 0.17 * (0.31 - 1.5) - 0.31 * (-0.22 + 1.5) - 6.0)
        self.assertAlmostEqual(high, 0.17 * (0.31 + 1.5) - 0.31 * (-0.22 - 1.5) - 6.0)
