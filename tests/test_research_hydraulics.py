"""Dimensional checks of the submerged synthetic fixture, not injury limits."""

import math
import unittest

from drillbench.studio.hydraulics import (
    Circuit,
    Supply,
    Tube,
    Bleeding,
    MMHG_PA,
    darcy,
    head_mmhg,
)


class Resistance(unittest.TestCase):
    def test_darcy_factor_and_reference_drops(self):
        t = Tube()
        self.assertAlmostEqual(darcy(200), 64 / 200, places=9)
        self.assertEqual(t.drop(0.0), 0)
        for q, dp in [(60, 14.3), (120, 33.4), (200, 108.1), (300, 225.6)]:
            self.assertLess(abs(t.drop(q) / dp - 1), 0.01)
            self.assertAlmostEqual(t.flow(t.drop(q)), q, places=8)

    def test_closed_valve_is_not_an_open_tube_at_zero_gauge(self):
        c = Circuit()
        reference = [
            (None, 24.2, 170, 170, 0),
            (0.0, 20.2, 222, 142, 80),
            (-20.0, 17.7, 256, 124, 132),
            (-40.0, 16.3, 274, 115, 159),
            (-80.0, 14.9, 293, 104, 189),
            (-120.0, 13.2, 316, 93, 223),
        ]
        previous = c.steady(Supply()).pressure_mmhg + 1
        for pv, p, i, o, s in reference:
            x = c.steady(Supply(vacuum_mmhg=pv))
            self.assertLess(x.pressure_mmhg, previous)
            previous = x.pressure_mmhg
            for value, target in zip(
                (x.pressure_mmhg, x.inlet, x.outlet, x.suction), (p, i, o, s)
            ):
                self.assertAlmostEqual(value, target, delta=target * 0.01)
            self.assertLess(x.error_ml, 1e-10)
            self.assertAlmostEqual(x.inlet, x.outlet + x.suction)
            self.assertEqual(x.storage, 0)

    def test_open_area_controls_flow_and_complete_seal_retains_load(self):
        c = Circuit()
        u = Supply(vacuum_mmhg=-80)
        results = [c.steady(u, open_fraction=a) for a in (1.0, 0.5, 0.1, 0.001, 0.0)]
        self.assertTrue(
            all(a.suction > b.suction for a, b in zip(results, results[1:]))
        )
        self.assertEqual(results[-1].suction, 0.0)
        self.assertAlmostEqual(results[-1].seal_mn, 21.4, delta=0.1)
        self.assertAlmostEqual(
            results[-1].seal_mn,
            (80 + results[-1].pressure_mmhg) * MMHG_PA * math.pi * 0.7**2 / 1000,
        )
        self.assertEqual(results[0].seal_mn, 0)
        self.assertEqual(c.steady(Supply(), open_fraction=0).seal_mn, 0)
        self.assertGreater(results[1].seal_mn, 0)
        self.assertAlmostEqual(results[-2].seal_mn / results[-1].seal_mn, 1, delta=0.01)

    def test_invalid_or_nonfinite_inputs(self):
        for operation in (
            lambda: Tube(length_mm=0),
            lambda: Tube(diameter_mm=math.inf),
            lambda: Supply(vacuum_mmhg=2),
            lambda: Supply(height_cm=-1),
            lambda: Supply(height_cm=101),
            lambda: Circuit(compliance=0.0),
            lambda: Bleeding(-0.1),
            lambda: darcy(0),
            lambda: Circuit().step(0.0, 0.0, Supply()),
            lambda: Tube().flow(math.nan),
            lambda: Tube().flow(100, 1.1),
            lambda: Tube().drop(-1),
            lambda: Tube().drop(20, 0),
        ):
            with self.assertRaises(ValueError):
                operation()


class CompliantChamber(unittest.TestCase):
    def test_blocked_outlet_and_pump_mismatch(self):
        c = Circuit()
        self.assertAlmostEqual(head_mmhg(50), 37, places=1)
        x = c.steady(Supply(outlet_open=False))
        self.assertEqual(x.outlet, 0)
        self.assertAlmostEqual(x.pressure_mmhg, head_mmhg(50))
        x = c.steady(Supply(height_cm=50 * 30 / head_mmhg(50)))
        self.assertAlmostEqual(x.pressure_mmhg, 19.6, delta=0.03)
        self.assertGreater(abs(x.pressure_mmhg - 12.13), 4.39)

    def test_mass_and_pressure_relaxation_for_three_compliances(self):
        for storage in (0.03, 0.1, 0.3):
            c = Circuit(compliance=storage)
            t = 60 * storage / (1 / c.r_in + 1 / c.r_out)
            if storage == 0.1:
                self.assertAlmostEqual(t, 0.296, delta=0.001)
            p0 = c.steady(Supply(vacuum_mmhg=-80)).pressure_mmhg
            closed = Supply()
            target = c.steady(closed).pressure_mmhg
            net = 0.0
            p = p0
            dt = 0.001
            for _ in range(1000):
                x = c.step(p, dt, closed)
                p = x.pressure_mmhg
                self.assertLessEqual(x.error_ml, 1e-12)
                self.assertAlmostEqual(x.inlet - x.outlet, x.storage, places=8)
                net += (x.inlet - x.outlet) * x.dt_s / 60
            self.assertAlmostEqual(net, storage * (p - p0), places=10)
            self.assertAlmostEqual(
                p, target + (p0 - target) * math.exp(-1 / t), delta=0.01
            )
            self.assertGreater(
                c.step(p, dt, Supply(outlet_open=False)).pressure_mmhg, p
            )
            x = c.step(p, dt, Supply(vacuum_mmhg=-120))
            self.assertLess(x.pressure_mmhg, p)
            self.assertGreater(x.inlet, target / c.r_out)

    def test_pressure_limited_open_sources_and_vacuum_can_restart_flow(self):
        model = Circuit()
        source = Bleeding(28.0, wall_conductance=0.001, vein_conductance=0.1)
        base = model.steady(Supply(), source)
        self.assertAlmostEqual(base.blood, (28 - base.pressure_mmhg) * 0.101)
        self.assertAlmostEqual(base.vein, 100 * base.wall)
        self.assertAlmostEqual(base.inlet + base.blood, base.outlet)
        self.assertEqual(model.steady(Supply(height_cm=60), source).blood, 0)
        self.assertGreater(
            model.steady(Supply(height_cm=60, vacuum_mmhg=-40), source).blood, 0
        )
        self.assertEqual(model.steady(Supply(), Bleeding(49.1)).blood, 0.0)
        for p in (28, 30, 50):
            self.assertEqual(source.flows(p), (0, 0))

    def test_zero_crossing_truncates_the_step_and_preserves_budget(self):
        model = Circuit()
        feed = Supply(height_cm=0.0, vacuum_mmhg=-80.0)
        x = model.step(0.05, 0.1, feed)
        self.assertTrue(x.air)
        self.assertEqual(x.pressure_mmhg, 0)
        self.assertLess(x.dt_s, 0.1)
        self.assertGreater(x.dt_s, 0.0)
        self.assertAlmostEqual(x.suction * x.dt_s / 60, 0.05 * model.compliance)
        self.assertLess(x.error_ml, 1e-12)
        self.assertFalse(model.step(0.0, 0.1, Supply(height_cm=0.0)).air)
        self.assertTrue(model.step(0.0, 0.1, feed).air)
        self.assertEqual(model.step(0.0, 0.1, feed).dt_s, 0.0)
        self.assertLess(model.step(20, 0.001, Supply(height_cm=0.0)).inlet, 0)
