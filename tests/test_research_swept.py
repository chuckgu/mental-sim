"""Geometric conservation through opening and closing finite volumes."""

from dataclasses import replace
from unittest import TestCase
import numpy as np

from drillbench.studio.patch_pressure import Patch
from drillbench.studio.wet_cells import evaluate
from drillbench.studio.swept import project


def wall(h, slope=(0.0, 0.0), *, side=3.0):
    patch = Patch([[0, 1, 2], [0, 2, 3]], side_mm=side)
    xy = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    grid = (
        [-1.5, -0.75, 0.5, 1.5],
        [-1.5, -0.6, 1.5],
        [-1.0, -0.7, -0.35, 0.0, 0.2, 0.5, 1.0],
    )
    return evaluate(patch, np.column_stack([xy, h + xy @ slope]), grid)


class Displacement(TestCase):
    def test_flat_piston_crosses_layers_with_no_horizontal_motion(self):
        for h, end in (
            (-0.4, 0.3),
            (0.3, -0.4),
            (-0.08, 0.0),
            (0.0, -0.08),
            (0.2, 0.2),
        ):
            a, b = wall(h), wall(end)
            sol = project(a, b)
            self.assertAlmostEqual(sol.out_mm3, 9 * max(end - h, 0.0), 12)
            self.assertAlmostEqual(sol.in_mm3, 9 * max(h - end, 0.0), 12)
            self.assertLess(np.abs(sol.residual_mm3()).max(), 1e-13)
            x, y, z = sol.flux_mm3
            np.testing.assert_allclose(x, 0.0, atol=1.0e-13)
            np.testing.assert_allclose(y, 0.0, atol=1.0e-13)
            # Swept height below each plane clips at both piston positions.
            dx, dy, t = np.ix_(
                np.diff(a.faces_mm[0]), np.diff(a.faces_mm[1]), a.faces_mm[2]
            )
            np.testing.assert_allclose(
                z,
                dx * dy * (np.maximum(t - h, 0.0) - np.maximum(t - end, 0.0)),
                rtol=0.0,
                atol=1.0e-13,
            )

    def test_only_top_carries_outflow_and_ingress(self):
        a, b = wall(0.0, (0.16, -0.17)), wall(0.0, (-0.16, 0.17))
        sol = project(a, b)
        self.assertGreater(sol.out_mm3, 0.01)
        self.assertAlmostEqual(sol.out_mm3, sol.in_mm3, 12)
        self.assertLess(np.abs(sol.residual_mm3()).sum(), 1e-13)
        for k, flux in enumerate(sol.flux_mm3):
            np.testing.assert_array_equal(flux.take(0, axis=k), 0.0)
            if k != 2:
                np.testing.assert_array_equal(flux.take(-1, axis=k), 0.0)
        for f, r in zip(sol.flux_mm3, project(b, a).flux_mm3, strict=True):
            np.testing.assert_allclose(f, -r, rtol=0.0, atol=1.0e-13)

    def test_exact_discrete_gradient_is_cancelled(self):
        a = wall(-0.1, (0.14, 0.07))
        psi = np.random.default_rng(2).normal(size=a.volume_mm3.shape)
        star = [np.zeros_like(s) for s in a.area_mm2]
        for k, f in enumerate(a.faces_mm):
            centre = (f[1:] + f[:-1]) / 2
            sl = [slice(None)] * 3
            sl[k] = slice(1, -1)
            star[k][tuple(sl)] = np.diff(psi, axis=k) / np.diff(centre).reshape(
                [(-1 if i == k else 1) for i in range(3)]
            )
            if k == 2:
                star[k][:, :, -1] = -psi[:, :, -1] / (f[-1] - centre[-1])
        corrected = project(a, a, predict_mm=star)
        for f in corrected.flux_mm3:
            np.testing.assert_allclose(f, 0.0, atol=2.0e-13)

    def test_circulation_preserved_on_static_wall(self):
        a = wall(0.0)
        star = [np.zeros_like(s) for s in a.area_mm2]
        for k, i, j, q in (
            (0, 1, 0, 0.3),
            (0, 1, 1, -0.3),
            (1, 0, 1, -0.3),
            (1, 1, 1, 0.3),
        ):
            star[k][i, j, -1] = q / a.area_mm2[k][i, j, -1]
        for k, f in enumerate(project(a, a, predict_mm=star).flux_mm3):
            np.testing.assert_allclose(f, a.area_mm2[k] * star[k], atol=1.0e-14)

    def test_no_invented_fluid_layer_or_closed_top(self):
        a = wall(0.0)
        for b in (wall(-1.01), wall(1.02), replace(a, volume_mm3=-a.volume_mm3)):
            with self.assertRaises(ValueError):
                project(a, b)
        with self.assertRaises(ValueError):
            project(a, a, predict_mm=(a.volume_mm3,) * 3)
        top = a.area_mm2[2].copy()
        top[:, :, -2] = 0.0
        sealed = replace(a, area_mm2=(*a.area_mm2[:2], top))
        with self.assertRaises(ArithmeticError):
            project(sealed, sealed)


class Transfer(TestCase):
    def test_vanished_dye_enters_liquid_instead_of_being_dropped(self):
        from drillbench.studio.swept import carry

        a, b = wall(-0.4), wall(0.45)
        initial = np.zeros_like(a.volume_mm3)
        initial[:, :, 1] = 1.0
        old = float((initial * a.volume_mm3).sum())
        step = project(a, b)
        result = carry(step, initial, inflow=0.0)
        self.assertGreater(result.left_mm3, 0.0)
        self.assertGreater(result.out_mm3, 0.0)
        self.assertAlmostEqual(result.left_mm3 + result.out_mm3, old, 12)
        self.assertTrue(np.all(result.c[b.volume_mm3 == 0.0] == 0.0))
        self.assertGreaterEqual(result.c.min(), 0.0)
        self.assertLessEqual(result.c.max(), 1.0)

    def test_pure_water_stays_pure_and_uniform_fields_remain_uniform_in_thin_layers(
        self,
    ):
        from drillbench.studio.swept import carry

        rng = np.random.default_rng(81)
        a = wall(0.20000000001)
        for k in range(40):
            b = wall(rng.uniform(-0.32, 0.32), rng.uniform(-0.16, 0.16, 2))
            step = project(a, b)
            initial = np.where(a.volume_mm3 > 0, 0.31, 0.0)
            r = carry(step, initial, inflow=0.31)
            np.testing.assert_allclose(
                r.c[b.volume_mm3 > 0], 0.31, rtol=0, atol=1.0e-10
            )
            self.assertAlmostEqual(r.out_mm3, step.out_mm3 * 0.31, 12)
            self.assertAlmostEqual(r.error_mm3, 0, 12)
            a = b

    def test_dye_mass_does_not_increase_during_wash(self):
        from drillbench.studio.swept import carry

        a = wall(0.0, (0.1, 0.1))
        initial = np.ones_like(a.volume_mm3)
        for i in range(10):
            b = wall(0.0, ((-1) ** (i + 1) * 0.1, 0.1))
            step = project(a, b)
            clean = carry(step, initial, inflow=0.0)
            self.assertLess(clean.left_mm3, float((initial * a.volume_mm3).sum()))
            self.assertAlmostEqual(clean.error_mm3, 0, 12)
            self.assertGreaterEqual(clean.c.min(), -1.0e-12)
            self.assertLessEqual(clean.c.max(), 1.0 + 1.0e-12)
            a = b
            initial = clean.c

    def test_no_silent_repair_of_invalid_mass(self):
        from drillbench.studio.swept import carry

        a = wall(0.0)
        step = project(a, wall(0.2))
        with self.assertRaises(ValueError):
            carry(step, np.ones((1, 1, 1)), inflow=0.0)
        with self.assertRaises(ValueError):
            carry(step, a.volume_mm3, inflow=-0.2)
        with self.assertRaises(ValueError):
            carry(step, np.full_like(a.volume_mm3, float("nan")), inflow=0.0)

    def test_rising_piston_exact_two_volume_mixing(self):
        # Bottom half was dyed and loses 0.1 mm thickness. A clean top
        # cell of depth 0.5 mm receives that dye while it discharges 0.1 mm.
        from drillbench.studio.swept import carry

        patch = Patch([[0, 1, 2], [0, 2, 3]], side_mm=1.0)
        xy = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])

        def state(height):
            return evaluate(
                patch,
                np.column_stack([xy, np.full(4, height)]),
                ([-0.5, 0.5], [-0.5, 0.5], [0.0, 0.5, 1.0]),
            )

        step = project(state(0.1), state(0.2))
        r = carry(step, np.array([[[1.0, 0.0]]]), inflow=0.0)
        self.assertAlmostEqual(r.c[0, 0, 1], 0.1 / 0.6, 13)
        self.assertAlmostEqual(r.out_mm3, 0.1**2 / 0.6, 13)
        self.assertAlmostEqual(r.error_mm3, 0.0, 13)
        self.assertGreater(
            r.out_mm3, 0.0
        )  # numerical mixing before the exact front arrives
