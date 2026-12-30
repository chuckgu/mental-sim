"""The perfused, unheated and thermal inserts share one pressure/blood solve."""

from unittest import TestCase
from dataclasses import replace
import numpy as np
from drillbench.studio.current import Chamber
from drillbench.studio.ligament import SITE_Z, Contact
from drillbench.studio.window import ChamberInsert, Access
from drillbench.studio.hydraulics import Supply
from drillbench.studio.hemostasis import ThermalWindow, Setting
from drillbench.studio.thermometry import Electrode

TIP = Contact((0.0, -1.38, -5.88), "probe")


def access(n=3):
    box = Chamber(1 / n)
    x, y, z = box.xyz
    stock = (
        (np.abs(x) > 2.0) & (np.abs(x) < 5.0) & (np.abs(y) < 4.0) & (z < 0) & (z > -6.0)
    )
    return Access(box, stock, {})


def bench(*, cut=True, gate=True, n=3):
    # Place the probe after an independent mechanical traverse. No heat or
    # hydraulic state is copied from a treatment run.
    w = ThermalWindow(access(n), initial=TIP, backed=gate)
    if cut:
        for y in np.linspace(-1.65, 1.65, 275):
            w.insert.step(Contact((0.0, float(y), SITE_Z), "blade"), 0.002)
        w.insert.step(TIP, w.dt)
        w.refresh()
    return w


class ThermalBench(TestCase):
    def test_unbacked_cold_extension_matches_original_even_after_a_cut(self):
        tip = Contact((0.0, -1.65, SITE_Z + 0.10), "blade")
        f = access()
        old = ChamberInsert(f, initial=tip)
        new = ThermalWindow(f, initial=tip, backed=False)
        for y in np.linspace(-1.65, -1.08, 81):
            q = Contact((0.0, float(y), SITE_Z + 0.1), "blade")
            self.assertEqual(old.move(q), new.move(q))
        self.assertEqual(old.report(), new.report())
        self.assertEqual(old.insert.released_paths, 1)
        np.testing.assert_array_equal(
            old.blood.concentration.numpy(), new.blood.concentration.numpy()
        )
        self.assertIsNone(new.blood.heat)
        self.assertIsNone(new.transfer)

    def test_zero_power_control_with_thermal_bookkeeping_is_bitwise_equal(self):
        base, monitor = bench(), bench()
        for w in (base, monitor):
            for _ in range(4):
                w.move(TIP)
            w.mount(Setting(saline_c=37.0), track_heat=w is monitor)
        for _ in range(10):
            feed = Supply(50.0, -20.0)
            self.assertEqual(base.move(TIP, feed), monitor.move(TIP, feed))
        self.assertEqual(base.report(), monitor.report())
        np.testing.assert_array_equal(
            base.blood.concentration.numpy(), monitor.blood.concentration.numpy()
        )
        np.testing.assert_array_equal(
            base.water.face.numpy(), monitor.water.face.numpy()
        )
        t = monitor.transfer
        self.assertEqual(t.field.temperature.numpy().min(), 37.0)
        self.assertEqual(t.field.temperature.numpy().max(), 37.0)
        self.assertEqual(t.field.omega.numpy().max(), 0.0)
        self.assertEqual(t.report().relative, 0.0)
        self.assertGreater(monitor.unload()["latent_bleed_ml_min"], 0.1)
        self.assertEqual(monitor.report()["legacy_issued"], 0.0)

    def test_unloaded_vessel_flow_falls_but_the_second_opening_can_still_bleed(self):
        w = bench()
        w.mount(Setting())
        latent = w.unload()
        self.assertGreater(latent["latent_bleed_ml_min"], 0.1)
        for _ in range(75):
            w.move(TIP, power_w=40.0)
        signal = w.unload()
        self.assertGreater(signal["latent_bleed_ml_min"], 0.1)
        self.assertLess(signal["latent_bleed_ml_min"], latent["latent_bleed_ml_min"])
        self.assertLess(signal["patency"][0], signal["patency"][1])
        self.assertGreater(signal["nerve_dose"], 0.0)
        self.assertAlmostEqual(signal["electrical_j"], 3.0)
        self.assertLess(signal["heat_error"], 1e-6)
        self.assertLess(w.report()["blood_error"], 1e-6)
        self.assertEqual(w.insert.tissue.net_heat, 0.0)
        for i in range(32):
            w.move(replace(TIP, tip_mm=(0.0, -1.38, -5.88 + 0.01 * (i + 1))))
        self.assertLessEqual(
            w.unload()["latent_bleed_ml_min"], signal["latent_bleed_ml_min"] + 1e-12
        )
        self.assertLess(w.unload()["heat_error"], 1e-6)
        self.assertLess(w.report()["blood_error"], 1e-6)

    def test_without_an_incision_there_is_no_source_even_with_a_hot_probe(self):
        w = bench(cut=False)
        w.mount(Setting(covered=False))
        for _ in range(6):
            w.move(TIP, power_w=20.0)
        self.assertEqual(w.unload()["latent_bleed_ml_min"], 0.0)
        self.assertEqual(w.report()["blood_ml"], 0.0)
        self.assertAlmostEqual(w.unload()["electrical_j"], 0.12)
        self.assertLess(w.unload()["heat_error"], 1e-6)

    def test_pulse_requires_stationary_contact_and_cannot_reset_temperature(self):
        w = bench()
        for p in (20.0, float("nan"), -1.0):
            self.assertRaises(ValueError, w.move, TIP, power_w=p)
        w.mount(Setting())
        self.assertRaises(RuntimeError, w.mount, Setting())
        shifted = replace(TIP, tip_mm=(0.0, -1.38, -5.879))
        self.assertRaises(ValueError, w.move, shifted, power_w=10.0)
        self.assertEqual(w.step_count, 0)
        self.assertRaises(ValueError, Setting, gap_mm=0.1)
        self.assertRaises(ValueError, Setting, saline_c=38.0)
        self.assertRaises(ValueError, Setting, tip=Electrode())
        w = bench(gate=False)
        self.assertRaises(RuntimeError, w.mount, Setting())

    def test_electrode_contact_exists_even_if_only_the_saline_is_cooling(self):
        sham = bench()
        sham.mount()
        self.assertGreater(sham.transfer.contact.numpy().sum(), 0.0)
        self.assertGreater(sham.transfer.field.share.numpy().sum(), 0.99)
        for _ in range(5):
            sham.move(TIP)
        self.assertEqual(sham.unload()["electrical_j"], 0.0)
        self.assertEqual(sham.transfer.field.omega.numpy().max(), 0.0)
        self.assertLess(sham.transfer.report().solid_delta_j, 0.0)
        sham.move(replace(TIP, tip_mm=(0.0, -1.38, -5.87)))
        self.assertEqual(sham.transfer.contact.numpy().sum(), 0.0)

    def test_failed_mount_does_not_leave_the_fixture_locked(self):
        w = ThermalWindow(access(), initial=Contact((0.0, -1.38, 0.5), "probe"))
        self.assertRaises(ValueError, w.mount)
        self.assertIsNone(w.registered)
        self.assertFalse(w.insert.fixed)
        self.assertIsNone(w.blood.heat)

    def test_changing_only_the_hidden_nerve_does_not_reveal_it_in_the_cold_observation(
        self,
    ):
        a, b = bench(), bench()
        for w, d in ((a, 2 / 3), (b, 2.0)):
            w.mount(Setting(gap_mm=d))
            w.move(TIP)
        self.assertEqual(a.report(), b.report())
        self.assertNotEqual(a.unload()["gap_mm"], b.unload()["gap_mm"])
        np.testing.assert_array_equal(a.water.kind.numpy(), b.water.kind.numpy())
        self.assertEqual(a.unload()["patency"], [1.0, 1.0])

    def test_air_crossing_books_only_the_accepted_last_interval(self):
        from drillbench.studio.occult import Rig, Feed

        w = bench(cut=False)
        w.water.circuit = Rig()
        w.water.pressure = 0.001
        w.mount()
        q = w.move(TIP, Feed(50.0, -80.0, irrigation=False), power_w=10.0)
        self.assertTrue(q.air)
        self.assertGreater(q.dt_s, 0.0)
        self.assertLess(q.dt_s, w.dt)
        self.assertEqual(w.unload()["thermal_s"], q.dt_s)
        self.assertAlmostEqual(w.unload()["electrical_j"], 10.0 * q.dt_s)
        self.assertAlmostEqual(w.report()["time_s"], q.dt_s)
        self.assertEqual(w.report()["pressure_mmhg"], 0.0)
        self.assertRaises(ValueError, w.move, TIP)
