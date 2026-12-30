"""Contact, suction loss and release share the same constrained displacement."""

from unittest import TestCase

import numpy as np


class Suction(TestCase):
    def test_unilateral_reaction_cannot_hold_on_release(self):
        from drillbench.studio.spring_mode import calibrated

        s = calibrated("nerve").start()
        x = s.step(0.001, lambda _: -0.01, minimum=-0.04)
        self.assertAlmostEqual(x, -0.04)
        self.assertGreater(s.boundary_n, 0.0)
        self.assertLess(abs(s.residual_n), 1.0e-10)
        for _ in range(200):
            s.step(0.001, minimum=-0.04)
        self.assertEqual(s.boundary_n, 0.0)
        self.assertGreater(s.x, -0.02)

    def test_closed_valve_and_open_gap_controls(self):
        from drillbench.studio.aspiration import Chamber, Command

        for command in [Command(0.1, None), Command(0.6, -80.0)]:
            env = Chamber("dura", initial_mm=command.offset_mm)
            for _ in range(20):
                r = env.step(command, 0.001)
                self.assertFalse(r.contact)
                self.assertAlmostEqual(r.normal_mn, 0.0, places=10)
                self.assertAlmostEqual(r.displacement_mm, 0.0, places=9)
                self.assertLess(abs(r.flow.residual), 1.0e-7)
                self.assertEqual(r.flow.suction > 0, command.vacuum_mmhg is not None)
            self.assertEqual(env.events, 0)

    def test_draw_in_then_detach_without_moving_tool(self):
        from drillbench.studio.aspiration import Chamber, Command

        state = Chamber("dura", initial_mm=0.04)
        open_valve = Command(0.04, -80.0)
        for _ in range(120):
            r = state.step(open_valve, 0.0005)
            self.assertGreaterEqual(r.gap_mm, -1.0e-11)
            self.assertLess(abs(r.balance_n), 1.0e-8)
            self.assertGreaterEqual(r.normal_mn, 0.0)
            self.assertAlmostEqual(r.normal_mn * r.gap_mm, 0.0, places=9)
            if r.contact:
                self.assertGreater(r.normal_mn, 0.0)
                self.assertLess(r.flow.open_fraction, 1.0)
        self.assertEqual(state.events, 1)
        self.assertTrue(r.contact)
        self.assertGreater(state.contact_s, 0.0)
        for _ in range(80):
            r = state.step(Command(0.04, None), 0.0005)
        self.assertFalse(r.contact)
        self.assertGreater(r.gap_mm, 0.01)
        self.assertEqual(state.events, 1)
        self.assertAlmostEqual(r.offset_mm, 0.04)

    def test_slew_limits_and_invalid_commands(self):
        from drillbench.studio.aspiration import Chamber, Command

        self.assertRaises(ValueError, Command, -0.01, -20.0)
        self.assertRaises(ValueError, Command, 0.1, 1.0)
        self.assertRaises(ValueError, Command, np.nan, -30.0)
        env = Chamber("muscle", initial_mm=0.5)
        r = env.step(Command(0.1, -20.0), 0.001)
        self.assertGreaterEqual(r.offset_mm, 0.45 - 1.0e-13)
        self.assertGreater(r.gap_mm, 0.0)
        self.assertEqual(env.events, 0)
