"""Policy-side closure and the electrode thermometer stay on different sides."""

import numpy as np
from unittest import TestCase
from dataclasses import fields
from drillbench.studio.rf_task import Entry, Command, trajectory, pressure_report
from drillbench.studio.rf_window import RFWindow, Parameters
from drillbench.studio.window import Access, Chamber
from drillbench.studio.probe_path import TARGETS
from drillbench.studio.field_view import COUNTS


class Motion(TestCase):
    def test_press_has_a_travel_cost_in_both_directions(self):
        for dt in (0.001, 0.0005):
            t = TARGETS["first"]
            action = Command("second", closure_mm=0.88)
            height = 0.88
            for i in range(round(0.852 / dt)):
                here, new = trajectory(t, height, action, dt)
                self.assertLessEqual(abs(height - new), 10 * dt + 1e-10)
                if here != t:
                    self.assertEqual(new, 0.0)
                    self.assertEqual(height, 0.0)
                if i < round(0.852 / dt) - 1:
                    self.assertFalse(here == TARGETS["second"] and new == 0.88)
                t, height = here, new
            self.assertEqual(t, TARGETS["second"])
            self.assertEqual(height, 0.88)

    def test_bad_actions_and_dry_signal_are_rejected(self):
        for kw in (
            dict(power_w=41),
            dict(closure_mm=0.89),
            dict(closure_mm=True),
            dict(closure_mm=-0.01),
            dict(closure_mm=float("nan")),
            dict(target="lift", closure_mm=0.01),
            dict(target="lift", power_w=1),
        ):
            with self.assertRaises(ValueError):
                Command(**kw)

    def test_fixed_instrument_public_state_has_no_hidden_geometry(self):
        box = Chamber()
        x, y, z = box.xyz
        a = Access(
            box, (abs(x) > 2) & (abs(x) < 5) & (abs(y) < 4) & (z < 0) & (z > -6), {}
        )
        w = RFWindow(a, initial=TARGETS["first"])
        e = Entry(w, setting=Parameters(resolution=3))
        self.assertEqual(
            {f.name for f in fields(e.observe())},
            {
                "time_s",
                "view",
                "tip_mm",
                "station",
                "height_cm",
                "irrigation",
                "vacuum_mmhg",
                "transmission_rgb",
                "shape",
                "closure_mm",
            },
        )
        self.assertEqual(e.observe().closure_mm, 0)
        self.assertFalse(e.observe().view.flags.writeable)
        with self.assertRaises(ValueError):
            e.step(Command(closure_mm=0.88, power_w=1))
        self.assertEqual(w.clock_s, 0.0)
        e.step(Command(closure_mm=0.88))
        self.assertEqual(e.observe().closure_mm, 0.88)
        self.assertEqual(e.observe().shape, "split")
        self.assertEqual(e.observe().time_s, 0.1)
        e.step(Command(closure_mm=0.88, power_w=0.1, pulse_ms=5))
        self.assertAlmostEqual(w.heating_s, 0.005)
        self.assertAlmostEqual(w.transfer.field.input_j, 0.0005)
        self.assertGreater(e.log[-1]["liquid_peak_c"][0], 0.0)
        self.assertIsNone(e.log[-1]["liquid_peak_c"][1])
        e.step(Command("lift"))
        self.assertEqual(e.observe().closure_mm, 0.0)
        self.assertEqual(e.observe().station, "moving")
        self.assertLess(w.unload()["heat_error"], 1.0e-6)


class Area(TestCase):
    def test_avg_colour_does_not_override_the_four_public_frames(self):
        from scripts.research.occult_fit import frozen

        def frame(n):
            a = np.full((*COUNTS.shape, 3), 255, np.uint8)
            a[:, :, 1][np.where(COUNTS > 0)[0][:n], np.where(COUNTS > 0)[1][:n]] = 127
            return a

        for counts, result in (
            ((0, 0, 0, 64), "dry"),
            ((322, 540, 540, 540), "bleeding"),
            ((100, 100, 110, 101), "unchecked"),
            ((0, 0, 0, 65), "unchecked"),
            ((64,), "unchecked"),
        ):
            self.assertEqual(
                pressure_report(frozen(), [frame(k) for k in counts]).status, result
            )
