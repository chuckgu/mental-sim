"""Cut and intact windows share fluid, blood, pressure and electrical clocks."""

from unittest import TestCase
from dataclasses import replace
import numpy as np
from drillbench.studio import rf_window
from drillbench.studio.hemostasis import ThermalWindow
from drillbench.studio.current import Chamber
from drillbench.studio.probe_path import TARGETS
from drillbench.studio.window import Access
from drillbench.studio.ligament import SITE_Z, Contact

TIP = TARGETS["first"]


def fixture(n=3):
    box = Chamber(1 / n)
    x, y, z = box.xyz
    stock = (abs(x) > 2) & (abs(x) < 5) & (abs(y) < 4) & (z < 0) & (z > -6)
    return Access(box, stock, {})


def opened(cls=rf_window.RFWindow, n=3, cut=True, device=None):
    w = cls(fixture(n), initial=TIP, device=device)
    if cut:
        for y in np.linspace(-1.65, 1.65, 275):
            w.insert.step(Contact((0.0, float(y), SITE_Z), "blade"), 0.002)
        w.insert.step(TIP, w.dt)
        w.refresh()
    return w


class Operation(TestCase):
    def test_unheated_saline_and_blood_exact_before_pressing(self):
        a = opened(ThermalWindow)
        a.mount(track_heat=False)
        b = opened()
        b.mount()
        for _ in range(5):
            a.move(TIP)
            b.move(TIP)
        self.assertEqual(a.report(), b.report())
        for u, v in (
            (a.water.face, b.water.face),
            (a.blood.concentration, b.blood.concentration),
        ):
            np.testing.assert_array_equal(u.numpy(), v.numpy())
        sense = b.unload()
        self.assertEqual(sense["electrical_j"], 0.0)
        self.assertEqual(sense["nerve_dose"], 0.0)
        self.assertEqual(sense["current"]["evaluations"], 0)

    def test_lift_and_pressure_steps_are_explicit(self):
        w = opened()
        w.mount()
        raised = replace(TIP, tip_mm=(*TIP.tip_mm[:2], TIP.tip_mm[2] + 0.005))
        for x in (0.011, -0.01, 0.89, float("nan")):
            with self.assertRaises(ValueError):
                w.move(TIP, closure_mm=x)
        with self.assertRaises(ValueError):
            w.move(TIP, closure_mm=0.01, power_w=1)
        w.move(TIP, closure_mm=0.01)
        with self.assertRaises(ValueError):
            w.move(raised)
        w.move(TIP, closure_mm=0.0)
        w.move(raised)
        with self.assertRaises(ValueError):
            w.move(raised, power_w=20.0)
        with self.assertRaises(ValueError):
            w.move(raised, closure_mm=0.01)

    def test_press_heat_and_retract_use_one_clock_and_keep_the_zero_pressure_target(
        self,
    ):
        w = opened()
        w.mount(rf_window.Parameters(shape="split", resolution=3))
        unloaded = w.unload()["latent_bleed_ml_min"]
        for i in range(88):
            w.move(TIP, closure_mm=(i + 1) / 100)
        self.assertTrue(w.transfer.patch.blocked.any())
        self.assertEqual(unloaded, w.unload()["latent_bleed_ml_min"])
        w.move(TIP, power_w=20.0)
        self.assertGreater(w.transfer.audit()["first_tissue_fraction"], 0.0)
        for i in range(88):
            w.move(TIP, closure_mm=(87 - i) / 100)
        self.assertFalse(w.transfer.patch.blocked.any())
        r = w.unload()
        self.assertLessEqual(r["latent_bleed_ml_min"], unloaded)
        self.assertAlmostEqual(r["electrical_j"], 0.02)
        self.assertAlmostEqual(r["thermal_s"], 0.177)
        self.assertLess(r["heat_error"], 1e-6)
        self.assertEqual(r["engine"], "atlas-l4-hemostasis/2")
        self.assertEqual(r["current"]["evaluations"], 1)
        w.report()

    def test_power_without_a_cut_cannot_invent_a_blood_source(self):
        w = opened(cut=False)
        w.mount(rf_window.Parameters(shape="coaxial", resolution=3))
        w.move(TIP, power_w=20)
        self.assertEqual(w.unload()["latent_bleed_ml_min"], 0)
        self.assertLess(w.unload()["heat_error"], 1e-6)
        self.assertFalse(w.blood.concentration.numpy().any())

    def test_reject_unphysical_settings_before_mount(self):
        for kw in (
            dict(shape="custom"),
            dict(saline_c=40),
            dict(resolution=7),
            dict(gap_mm=0.1),
            dict(fat_s_m=-0.1),
        ):
            with self.assertRaises(ValueError):
                rf_window.Parameters(**kw)
        w = opened(n=6)
        with self.assertRaises(ValueError):
            w.mount(rf_window.Parameters(resolution=3))
        self.assertIsNone(w.registered)
