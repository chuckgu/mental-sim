"""A full-step rotation control in addition to the planar and jet controls."""

import unittest

from scripts.research.vortex import vortex
from drillbench.studio.reflection import Reflected


class Rotation(unittest.TestCase):
    def test_twenty_ms_peak_on_both_grids(self):
        for n in (3, 6):
            with self.subTest(n=n):
                r = vortex(Reflected, n=n)
                self.assertAlmostEqual(r["exact"], 0.9902, places=4)
                self.assertLessEqual(r["relative_error"], 0.05)
                self.assertLessEqual(r["peak_divergence_s"], 1.0)

    def test_pressure_and_velocity_in_entire_first_ten_mm_from_100_to_300_ms(self):
        from scripts.research.vortex import jet_window

        for n in (3, 6):
            with self.subTest(n=n):
                r = jet_window(Reflected, n)
                self.assertEqual(len(r["time_ms"]), 41)
                self.assertEqual(r["planes"], 10 * n + 1)
                self.assertGreaterEqual(r["min_mean_core"], 0.9)
                self.assertGreaterEqual(r["min_mean_forward"], 0.9)
                self.assertLessEqual(r["max_mean_forward"], 1.1)
                self.assertGreaterEqual(r["min_balance"], 0.9)
                self.assertLessEqual(r["max_balance"], 1.1)
                self.assertGreaterEqual(r["min_correlation"], 0.9)
                self.assertGreaterEqual(r["min_raw_correlation"], 0.9)
                self.assertEqual(r["consecutive_pairs"], 201)
                self.assertEqual(r["leak"], 0.0)
                self.assertLess(r["flux_error"], 1.0e-6)

    def test_no_alternating_projection_after_suction_startup(self):
        from scripts.research.vortex import switch

        rows = {r["ms"]: r for r in switch(3)}
        self.assertEqual(rows[2]["theta"], 0.0)
        self.assertEqual(rows[3]["theta"], 0.9)
        for ms in (10, 20, 40):
            self.assertGreaterEqual(rows[ms]["correlation"], 0.9)
            self.assertGreaterEqual(rows[ms]["raw_correlation"], 0.9)

    def test_pressure_history_is_discarded_after_a_change_and_reset(self):
        from scripts.research.momentum import EMPTY
        from dataclasses import replace
        import numpy as np
        from drillbench.studio.bath import Resolution

        self.assertEqual(Resolution(hindered_n=4.48).engine, "atlas-l4-saline/4")
        self.assertEqual(
            Resolution(hindered_n=4.48, reflected=True).engine, "atlas-l4-saline/5"
        )
        f = Reflected()
        with self.assertRaises(RuntimeError):
            f.pressure_over_density()
        for bc in [
            EMPTY,
            replace(EMPTY, irrigation=150.0),
            replace(EMPTY, mouth=(3.0, 0.0, 1.0), suction=120.0),
            replace(EMPTY, rpm=60000.0),
        ]:
            f.update(None, bc)
            f.update(None, bc)
            self.assertEqual(f.theta, 0.0)
            prev = f.phi.numpy().astype(float)
            f.update(None, bc, dt=0.0005)
            self.assertEqual(f.theta, 0.9)
            np.testing.assert_allclose(
                f.pressure_over_density(),
                (0.9 * prev + f.phi.numpy()) * f.box.pitch / 0.0005,
            )
        f.update(None, EMPTY, reset=True)
        self.assertEqual(f.theta, 0.0)

    def test_only_interfaces_free_on_both_steps_carry_the_impulse(self):
        import numpy as np
        from drillbench.studio.reflection import _carry
        from scripts.research.vortex import EMPTY
        from drillbench.studio.current import STOCK

        f = Reflected()
        f._boundary(None, EMPTY, f.target)
        a = np.ones((*f.box.shape, 3), np.float32)
        f.face.assign(a * 3.0)
        f.star.assign(a * 2.0)
        old = f.kind.numpy().copy()
        old[11, 12, 13] = STOCK
        f.before.assign(old)
        for reflect in (1.0, 0.0):
            f._launch(
                _carry, f.kind, f.before, f.face, f.star, f.target, reflect, f.material
            )
            q = f.material.numpy()
            np.testing.assert_array_equal(q[11, 12, 13], 3.0)
            for axis in range(3):
                cell = np.array((11, 12, 13))
                cell[axis] -= 1
                self.assertEqual(q[tuple(cell)][axis], 3.0)
            np.testing.assert_array_equal(q[10, 11, 12], 4.0 if reflect else 3.0)
            np.testing.assert_array_equal(q[0], 0.0)
