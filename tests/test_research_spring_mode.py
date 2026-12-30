"""Projected dynamics must still be the same legacy nonlinear springs."""

import math
from unittest import TestCase
import numpy as np


class Projection(TestCase):
    def test_spring_work_matches_actual_kernel_on_every_structure(self):
        from drillbench.studio.spring_mode import Mode, raw_step
        from drillbench.studio.tissue_fixture import specimen, NAMES

        for key in NAMES:
            p = specimen(key)
            phi = np.zeros_like(p.rest)
            phi[:, 2] = (-np.exp(-0.22 * (p.rest**2).sum(axis=1))) * (~p.fixed)
            phi /= np.max(abs(phi))
            m = Mode(p, phi)
            initial = m.extension(0.0)

            def resistance(x, memory):
                before = p.rest + phi * x
                after = before.copy()
                raw_step(p, after, memory.copy(), [0.0, 0.0, 40.0], 0.0001, 0.88)
                # advance_l4 is overdamped with mobility 65.
                return -np.sum(phi * (after - before)) / (65 * 0.0001)

            bias = resistance(0.0, initial)
            for x in [-0.123, 0.0, 0.23]:
                memory = m.extension(0.065)
                self.assertAlmostEqual(
                    m.generalized(x, memory), resistance(x, memory) - bias, places=9
                )
                self.assertAlmostEqual(
                    m.generalized(x), resistance(x, m.extension(x)) - bias, places=9
                )

    def test_static_force_balance_and_symmetric_work(self):
        from drillbench.studio.spring_mode import Mode, Sphere, static
        from drillbench.studio.tissue_fixture import specimen

        p = specimen("ligament")
        phi = np.zeros_like(p.rest)
        phi[~p.fixed, 2] = -1.0
        m = Mode(p, phi)
        law = Sphere(m, 2.0, 1000.0)
        self.assertAlmostEqual(law.force(0.0, 0.0)[0], 0.0, delta=1e-12)
        x, f = static(m, 0.006, law, 0.3)
        self.assertTrue(0.0 < x < 0.3)
        self.assertAlmostEqual(f, 0.006 * m.generalized(x), places=11)
        self.assertAlmostEqual(law.force(x, 0.3)[1], f, places=11)
        self.assertRaises(ValueError, Mode, p, phi + 1.0)
        self.assertRaises(ValueError, Mode, p, phi * math.nan)
        self.assertRaises(ValueError, static, m, 0.0, law, 0.1)

    def test_modal_balance_and_zero_work_identity(self):
        from drillbench.studio.spring_mode import Mode, SpringState, Sphere
        from drillbench.studio.tissue_fixture import specimen

        p = specimen("nerve")
        phi = np.zeros_like(p.rest)
        # One unit of x must move the initially touching point by one mm.
        phi[:, 2] = -np.exp(-0.18 * p.rest[:, 1] ** 2) * (~p.fixed)
        first = np.argmin(np.linalg.norm(p.rest - [0.0, 0.0, p.touch_z(2.0)], axis=1))
        phi /= -phi[first, 2]
        m = Mode(p, phi)
        st = SpringState(m, 0.02, 0.0001)
        for _ in range(50):
            st.step(0.002)
        self.assertAlmostEqual(st.x, 0.0, places=12)
        probe = Sphere(m, 2.0, 1000.0)
        for h in np.linspace(0.0, 0.3, 51):

            def command(x):
                return probe.force(x, h)[0]

            st.step(0.002, command)
            self.assertLess(abs(st.residual_n), 1e-9)
        self.assertGreater(st.x, 0.1)
        self.assertLess(st.x, 0.3)
        for _ in range(1000):
            st.step(0.001)
        self.assertLess(abs(st.x), 0.001)
        self.assertRaises(ValueError, st.step, -0.001)
