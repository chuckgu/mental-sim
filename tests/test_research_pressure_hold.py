"""Extra /1 comparisons and diagnostics. Keep them out of the original 35."""

from dataclasses import replace
import unittest

from drillbench.studio.bleed import reference, Observation
from drillbench.studio.cannula import PORTAL
from drillbench.studio.hydraulics import Circuit, Supply, Bleeding
from scripts.research.bleed_study import design
from scripts.research.pressure_hold import (
    Hold,
    supplements,
    main_actions,
    estimate,
    closed_head,
    threshold_height,
)

LIGHT = Observation(0.0, (0.8, 0.8, 0.8), 170.0, 170.0, 0.0, 24.0, PORTAL, 50.0, False)
RED = replace(LIGHT, transmission_rgb=(0.8, 0.7, 0.6))


class HoldControl(unittest.TestCase):
    def test_new_episodes_are_separate_and_only_use_sensor_and_colour(self):
        self.assertEqual(len(list(design())), 35)
        extra = list(supplements())
        self.assertEqual({c.pressure for c in extra}, {8.3, 28.0, 49.1})
        self.assertEqual(len(extra), 3)
        self.assertFalse({c.key for c in extra} & {c.key for c in design()})
        for c in extra:
            self.assertTrue(c.sensor)
            self.assertEqual(c.vacuum, -20.0)
        with self.assertRaises(ValueError):
            Hold()(replace(LIGHT, pressure_mmhg=None))
        f = Hold()
        g = reference("sweep", vacuum=-20)
        for i in range(200):
            o = replace(LIGHT, time_s=i * 0.1)
            self.assertEqual(f(o), g(o))

    def test_raise_only_on_red_and_hold_suction_and_motion(self):
        f = Hold()
        g = reference("sweep", vacuum=-20)
        x = f(RED)
        self.assertAlmostEqual(x.height_cm, 50 + 0.4 / 0.48)
        self.assertEqual(replace(x, height_cm=50.0), g(RED))
        self.assertEqual(f(replace(LIGHT, time_s=0.1)).height_cm, x.height_cm)
        self.assertEqual(
            f(replace(RED, time_s=0.2, pressure_mmhg=0.0, height_cm=90.0)).height_cm,
            100.0,
        )
        self.assertEqual(
            f(replace(RED, time_s=0.3, pressure_mmhg=40.0, height_cm=5.0)).height_cm,
            0.0,
        )
        for i in range(4, 56):
            x = f(replace(RED, time_s=i / 10))
            self.assertFalse(x.hemostasis)
            self.assertEqual(x.vacuum_mmhg, -20.0)
        self.assertEqual(f.target, 35.0)
        self.assertFalse(f(replace(LIGHT, time_s=5.6)).hemostasis)
        for i in range(57, 87):
            self.assertFalse(f(replace(RED, time_s=i / 10)).hemostasis)
        self.assertTrue(f(replace(RED, time_s=8.7)).hemostasis)

    def test_flow_roundoff_does_not_hide_chamber_pressure(self):
        for h in (25.0, 50.0, 59.5, 81.0):
            for v in (None, 0.0, -40.0, -120.0):
                s = Circuit().steady(Supply(h, v))
                o = replace(
                    LIGHT,
                    height_cm=h,
                    inlet_ml_min=5 * round(s.inlet / 5),
                    pressure_mmhg=None,
                )
                self.assertLessEqual(
                    abs(estimate(o) - s.pressure_mmhg), 0.18875 + 1e-10
                )

    def test_study_never_omits_an_immediate_terminal_action(self):
        d = [dict(action=0), dict(action=1, terminal_action=4)]
        self.assertEqual(main_actions(d), [1, 4])
        self.assertEqual(main_actions([dict(action=5, terminal_action=1)]), [1])
        self.assertEqual(main_actions([dict(action=0), dict(action=1)]), [1])

    def test_possible_pressures_and_assumptions(self):
        self.assertLess(closed_head(60, 0.1422, 49.1, 0.3), 30)
        self.assertGreater(closed_head(60, 0.463, 0.0, 0.0), 37)
        limit = threshold_height(0.463, 49.1, 0.3)
        self.assertAlmostEqual(closed_head(limit, 0.463, 49.1, 0.3), 37.0)
        self.assertTrue(57 < limit < 58)
        for r in (0.061, 0.143, 0.463):
            self.assertLess(closed_head(50, r, 49.1, 0.3), 37.0)
        f = Circuit().steady(Supply(50, outlet_open=False), Bleeding(49.1, 0.3))
        self.assertGreater(f.pressure_mmhg, 37.0)
