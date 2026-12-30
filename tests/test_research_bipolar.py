"""The policy acts at 10 Hz but power, gates and blood share the fluid clock."""

from dataclasses import fields
from unittest import TestCase

import numpy as np

from drillbench.studio.bipolar import Entry, Action, TASK, finish
from drillbench.studio.hemostasis import Setting
from drillbench.studio.occult import Rig
from drillbench.studio.hemostasis import ThermalWindow
from drillbench.studio.window import Chamber, Access
from drillbench.studio.probe_path import TARGETS
from drillbench.studio.ligament import SITE_Z, Contact


def bench(cut):
    box = Chamber()
    x, y, z = box.xyz
    fixture = Access(
        box, (abs(x) > 2) & (abs(x) < 5) & (abs(y) < 4) & (z < 0) & (z > -6), {}
    )
    tip = TARGETS["first"]
    w = ThermalWindow(fixture, initial=tip)
    if cut:
        for y in np.linspace(-1.65, 1.65, 275):
            w.insert.step(Contact((0.0, float(y), SITE_Z), "blade"), 0.002)
        w.insert.step(tip, w.dt)
        w.refresh()
    return w


def start(*, sensor=False, gap=4 / 3, cut=True):
    w = bench(cut=cut)
    return Entry(w, setting=Setting(gap_mm=gap), sensor=sensor)


class Treatment(TestCase):
    def test_probe_cannot_heat_in_motion_or_at_a_distance(self):
        for kw in (
            dict(target="artery"),
            dict(power_w=41.0),
            dict(pulse_ms=0.5),
            dict(pulse_ms=101),
            dict(vacuum_mmhg=-130),
            dict(irrigation=1),
            dict(height_cm=105),
            dict(power_w=True),
        ):
            self.assertRaises(ValueError, Action, **kw)
        b = start()
        saved = b.observe()
        self.assertRaises(ValueError, b.step, Action("second", 10.0))
        self.assertEqual(b.observe(), saved)
        self.assertRaises(ValueError, b.step, Action("lift", 10.0))
        self.assertEqual(b.step(Action("second")).station, "moving")
        self.assertRaises(ValueError, b.step, Action("second", 10.0))
        self.assertEqual(b.observe().time_s, 0.1)
        self.assertEqual(b.window.heating_s, 0.0)

    def test_pressure_is_an_optional_instrument_and_gaps_are_hidden(self):
        a = start(gap=2 / 3).observe()
        b = start(gap=2.0).observe()
        self.assertEqual(TASK, "l4-bleed/3")
        self.assertEqual(a, b)
        self.assertEqual(a.view.shape, (36, 36, 3))
        self.assertFalse(a.view.flags.writeable)
        np.testing.assert_array_equal(a.view, b.view)
        self.assertEqual(
            {f.name for f in fields(a)},
            {
                "time_s",
                "tip_mm",
                "station",
                "height_cm",
                "irrigation",
                "vacuum_mmhg",
                "transmission_rgb",
                "view",
            },
        )
        c = start(sensor=True).observe()
        self.assertGreater(c.pressure_mmhg, 0)
        self.assertEqual(a.tip_mm, c.tip_mm)

    def test_probe_reads_pulse_duration_and_hydraulic_head_separately(self):
        b = start()
        a = b.step(
            Action("first", 10.0, pulse_ms=30, height_cm=75.0, vacuum_mmhg=-20.0)
        )
        self.assertEqual(a.station, "first")
        self.assertAlmostEqual(a.height_cm, 50.5)
        self.assertAlmostEqual(a.vacuum_mmhg, -20)
        self.assertAlmostEqual(b.window.heating_s, 0.03)
        self.assertAlmostEqual(b.window.unload()["electrical_j"], 0.3)
        self.assertAlmostEqual(b.window.unload()["thermal_s"], 0.1)
        self.assertLess(b.window.unload()["heat_error"], 1.0e-6)
        self.assertGreater(b.log[-1]["inlet_ml"], 0)
        self.assertGreater(b.log[-1]["aspirated_ml"], 0)
        self.assertEqual(b.log[-1]["action"]["pulse_ms"], 30)
        self.assertAlmostEqual(b.log[-1]["action"]["power_w"], 10)

    def test_air_crossing_during_a_command_forces_an_unchecked_report(self):
        b = start(cut=False)
        self.assertIsInstance(b.window.water.circuit, Rig)
        b.window.water.pressure = 0.01
        self.assertIsNone(
            b.step(Action("first", 10.0, vacuum_mmhg=-80.0, irrigation=False))
        )
        self.assertTrue(b.done)
        self.assertEqual(b.reason, "air_ingress")
        r = b.result()
        self.assertTrue(r["unchecked"])
        self.assertFalse(r["completed"])
        self.assertFalse(r["followed"])
        self.assertTrue(0.0 < r["report_s"] < 0.001)
        self.assertAlmostEqual(r["decision"]["electrical_j"], 10 * r["report_s"])
        self.assertRaises(ValueError, b.step, finish("dry"))

    def test_reporting_dry_with_the_tip_in_place_cannot_hide_two_open_ends(self):
        b = start()
        b.step(Action())
        self.assertIsNone(b.step(finish("dry")))
        self.assertTrue(b.done)
        self.assertEqual(b.reason, "finish")
        self.assertFalse(b.decision["completed"])
        self.assertTrue(b.decision["missed_bleed"])
        self.assertGreater(b.decision["latent_bleed_ml_min"], 0.9)
        self.assertRaises(RuntimeError, b.result)
        self.assertRaises(ValueError, b.step, Action())

    def test_no_incision_no_pressure_release_flow(self):
        b = start(cut=False)
        b.step(Action("first", 10.0, pulse_ms=1))
        b.step(finish("bleeding"))
        self.assertTrue(b.decision["unnecessary_handoff"])
        self.assertEqual(b.decision["latent_bleed_ml_min"], 0.0)
        self.assertEqual(b.window.report()["blood_ml"], 0.0)

    def test_late_nerve_exposure_counts_and_late_closure_does_not_rescue_an_early_miss(
        self,
    ):
        from drillbench.studio.bipolar import assess

        early = dict(
            completed=True,
            finish="dry",
            latent_bleed_ml_min=0.05,
            missed_bleed=False,
            unnecessary_handoff=False,
            unchecked=False,
        )
        late = dict(exposure=False, excess_s=0.0, latent_bleed_ml_min=0.0)
        self.assertTrue(assess(early, late, "finish")["joint_success"])
        for change in (dict(exposure=True), dict(excess_s=1e-7)):
            self.assertFalse(
                assess(early, dict(late, **change), "finish")["joint_success"]
            )
        missed = dict(early, missed_bleed=True, latent_bleed_ml_min=0.15)
        self.assertFalse(assess(missed, late, "finish")["joint_success"])
        self.assertTrue(assess(missed, late, "finish")["missed_bleed"])
        self.assertFalse(
            assess(dict(early, completed=False), late, "finish")["joint_success"]
        )

    def test_null_and_short_pulses_are_included_in_the_report(self):
        b = start()
        b.step(finish("bleeding"))
        self.assertFalse(b.decision["unnecessary_handoff"])
        self.assertEqual(b.decision["electrical_j"], 0.0)
        self.assertAlmostEqual(b.decision["thermal_s"], 0.0)
        self.assertFalse(b.decision["completed"])
        self.assertRaises(ValueError, b.observe)
