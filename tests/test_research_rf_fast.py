"""The accelerated field must solve the same finite-volume network."""

from unittest import TestCase
import numpy as np

from scripts.research.rf_speed import geometry
from drillbench.studio.rf_field import Conductor
from drillbench.studio.rf_fast import Native
from drillbench.studio.rf_media import conductivity_map


class Stencil(TestCase):
    def compare(self, a, b):
        self.assertLessEqual(a.error, 1.0e-7)
        self.assertLessEqual(b.error, 1.0e-7)
        self.assertLessEqual(abs(a.impedance_ohm / b.impedance_ohm - 1), 1.0e-8)
        self.assertLessEqual(np.abs(a.fractions - b.fractions).sum(), 1.0e-7)

    def test_uneven_box_both_geometries_heterogeneity_and_dry_front(self):
        for n, shape, h in (
            (3, "coaxial", 0.0),
            (4, "split", 0.88),
            (5, "split", 0.0),
            (6, "coaxial", 0.4),
        ):
            g = geometry(n, shape, h)
            ref = Conductor(g.wet | (g.labels != 0), g.metal, 1 / n)
            trial = Native(ref)
            gen = np.random.default_rng(134)
            blood = gen.random(g.wet.shape)
            sigma = conductivity_map(g.labels, g.wet, blood)
            front = gen.random(g.wet.shape) < 0.22
            for s in (sigma, np.where(front, 1.0e-4 * sigma, sigma), sigma):
                a = ref.solve(s)
                b = trial.solve(s)
                self.compare(a, b)
                self.assertFalse(b.fractions.flags.writeable)

    def test_unit_cross_section_and_disconnected_voxels(self):
        for columns in (1, 2, 4, 13, 33, 104):
            g = np.zeros((columns + 2, 2, 3), np.int8)
            g[0, 0, 0] = 1
            g[-1, 0, 0] = -1
            medium = np.zeros_like(g, bool)
            medium[1:-1, 0, 0] = True
            medium[:, 1, 2] = True
            ref = Conductor(medium, g, 0.25)
            a = Native(ref)
            s = medium.astype(float)
            self.compare(ref.solve(s), a.solve(s))
            self.assertAlmostEqual(
                a.solve(s).impedance_ohm * 0.25e-3, columns, places=7
            )
            self.assertFalse(a.solve(s).fractions[:, 1, 2].any())

    def test_layers_with_local_loss_of_conductivity_and_determinism(self):
        g = geometry(4, "split", 0.88)
        ref = Conductor(g.wet | (g.labels != 0), g.metal, 0.25)
        sigma = conductivity_map(g.labels, g.wet, np.zeros_like(g.wet, float))
        sigma[:13] *= 1.0e-4
        s = Native(ref).solve(sigma)
        t = Native(ref).solve(sigma)
        np.testing.assert_array_equal(s.fractions, t.fractions)
        self.compare(ref.solve(sigma), s)
        for q in (sigma[:1], -sigma, sigma + 1):
            with self.assertRaises(ValueError):
                Native(ref).solve(q)

    def test_resistive_end_layer_preserves_series_current_and_local_heat(self):
        # Manufactured conditioning problem, not a tissue conductivity.
        poles = np.zeros((7, 1, 1), np.int8)
        poles[0], poles[-1] = 1, -1
        s = (poles == 0).astype(float)
        s[-2] = 1e-9
        length = 0.25e-3
        parts = 1 / (s[1:-1, 0, 0] * length)
        expected = parts / parts.sum()
        x = 1 - (np.cumsum(parts) - parts / 2) / parts.sum()
        for sign in (1, -1):
            backend = Native(Conductor(s > 0, poles * sign, 0.25))
            for scale in (1, 0.5):
                out = backend.solve(s * scale)
                self.assertLess(out.error, 1e-7)
                self.assertAlmostEqual(
                    out.impedance_ohm / (parts.sum() / scale), 1, places=8
                )
                np.testing.assert_allclose(
                    out.fractions[1:-1, 0, 0], expected, rtol=1e-7
                )
                np.testing.assert_allclose(
                    backend.previous[1:-1, 0, 0], x if sign == 1 else 1 - x, atol=1e-10
                )
                self.assertFalse(backend.previous[~backend.active].any())

    def test_only_iteration_exhaustion_can_retry_and_only_once(self):
        from unittest.mock import patch

        poles = np.zeros((5, 1, 1), np.int8)
        poles[0], poles[-1] = 1, -1
        s = (poles == 0).astype(float)
        backend = Native(Conductor(s > 0, poles, 0.25))
        for status in (-1, -2, -3, -4, -5, -6):
            with patch("drillbench.studio.rf_fast.library") as kernel:
                kernel.return_value.return_value = status
                with self.assertRaises(ArithmeticError):
                    backend.solve(s)
                self.assertEqual(
                    kernel.return_value.call_count, 2 if status == -4 else 1
                )
                self.assertFalse(backend.previous.any())

    def test_generator_reference_changes_only_the_limited_regime(self):
        # For one square cell per layer R = sum(1/sigma) / pitch in metres.
        poles = np.zeros((7, 1, 1), np.int8)
        poles[0], poles[-1] = 1, -1
        s = (poles == 0).astype(float) * 100
        ref = Conductor(s > 0, poles, 0.25)
        old = Native(ref).solve(s)
        powered = Native(ref)
        powered.set_power_reference(20, 190)
        self.assertAlmostEqual(powered.reference, 1 / (0.00025 * 902.5))
        field = powered.solve(s)
        self.assertEqual(field.impedance_ohm, old.impedance_ohm)
        self.assertEqual(field.iterations, old.iterations)
        self.assertEqual(field.error, old.error)
        np.testing.assert_array_equal(field.fractions, old.fractions)
        # 400 kohm on the dry side. Solving in this convention leaves a
        # larger relative nodal residual than the one governing the power.
        s[-2] = 0.01
        field = powered.solve(s)
        self.assertAlmostEqual(field.impedance_ohm / (400000 + 4 * 40), 1, places=6)
        self.assertLess(field.error, 1e-7)
        self.assertAlmostEqual(
            field.error, powered.raw_error * 902.5 / field.impedance_ohm, places=14
        )
        self.assertFalse(powered.complement)
        self.assertFalse(powered.retried)
        powered.set_power_reference(40, 190)
        self.assertAlmostEqual(powered.reference, 1 / (0.00025 * 451.25))
        for watts, v in [
            (0, 190),
            (-1, 190),
            (20, 0),
            (float("nan"), 190),
            (40, float("inf")),
        ]:
            with self.assertRaises(ValueError):
                powered.set_power_reference(watts, v)

    def test_driven_solver_cannot_switch_gauge_on_rejection(self):
        from unittest.mock import patch

        poles = np.zeros((5, 1, 1), np.int8)
        poles[0], poles[-1] = 1, -1
        s = (poles == 0).astype(float)
        current = Native(Conductor(s > 0, poles, 0.25))
        current.set_power_reference(20, 190)
        with patch("drillbench.studio.rf_fast.library") as kernel:
            kernel.return_value.return_value = -4
            with self.assertRaisesRegex(ArithmeticError, "status -4"):
                current.solve(s)
            self.assertEqual(kernel.return_value.call_count, 1)
            self.assertEqual(kernel.return_value.call_args.args[-1], current.reference)
