"""Control timing and conservation before scoring a full bleed trial."""

import math
import unittest
from dataclasses import replace
import numpy as np
from drillbench.studio.perfusion import (
    Control,
    ChamberRun,
    above,
    PRESSURE,
    move_height,
)
from drillbench.studio.wet import Experiment, irrigate
from drillbench.studio.wound import Lesion
from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.hydraulics import Supply


class Controls(unittest.TestCase):
    def test_limits_and_units(self):
        for overrides in (
            dict(valve=1),
            dict(height_cm=101),
            dict(vacuum_mmhg=-121),
            dict(vacuum_mmhg=0.01),
            dict(mouth_mm=(0, 0, np.nan)),
            dict(mouth_mm=[1, 0, 0]),
            dict(drill_stop=None),
            dict(hemostasis=1),
        ):
            with self.assertRaises(ValueError):
                Control(**overrides)
        self.assertIsNone(Control(vacuum_mmhg=-120).feed(50.0).vacuum_mmhg)
        self.assertEqual(Control(valve=True, vacuum_mmhg=0).feed(50.0).vacuum_mmhg, 0)
        self.assertAlmostEqual(move_height(50.0, 100.0, 0.1), 50.5)
        self.assertAlmostEqual(move_height(50.0, 49.7, 0.1), 49.7)
        self.assertAlmostEqual(move_height(0.1, 0.0, 0.03), 0.0)

    def test_pressure_crossing_duration(self):
        self.assertEqual(PRESSURE, 37.0)
        for p, q, v in [
            (36, 40, 0.75),
            (40, 36, 0.75),
            (0, 37, 0),
            (37, 37, 0),
            (37, 38, 1),
            (50, 51, 1),
        ]:
            self.assertAlmostEqual(above(p, q, 0.25), v * 0.25)

    def test_closed_tube_is_not_a_particle_sink(self):
        from drillbench.studio.perfusion import gate_particles

        f = PressureFlow(Chamber())
        f.geometry(
            None, Boundary(tip=(0.0, 0.0, 17.0), mouth=(1.0, 2.0, 3.0), irrigation=0.0)
        )
        for v in (None, -40.0, 0.0, None):
            r = f.drive(Supply(vacuum_mmhg=v))
            gate_particles(f, r)
            self.assertEqual(
                np.count_nonzero(f.section.numpy() == 3), 0 if v is None else f.areas[3]
            )
            self.assertLess(f.check().relative, 1.0e-6)


class Coupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape = irrigate(Experiment(width=0), capture=False)

    def test_pause_freezes_stock_while_flow_and_height_continue(self):
        b = ChamberRun(self.tape, lesion=Lesion(8.3))
        cmd = Control(height_cm=60, mouth_mm=(3.0, 0.0, 0.8))
        b.advance(0.1, cmd)
        tip = b.rotor()[0]
        tick = b.tick()
        n = b.cloud.end
        released = b.source.time_s[:n].copy()
        next_s = b.source.time_s[n]
        vol = b.flux_ml.copy()
        self.assertGreater(n, 0)
        b.advance(0.2, replace(cmd, drill_stop=True, valve=True, vacuum_mmhg=-40))
        self.assertEqual(b.tick(), tick)
        self.assertEqual(b.cloud.end, n)
        self.assertEqual(b.rotor(), (tip, 0.0))
        np.testing.assert_array_equal(b.source.time_s[:n], released)
        self.assertAlmostEqual(b.source.time_s[n], next_s + 0.1)
        self.assertGreater(b.flux_ml[2], vol[2])
        self.assertAlmostEqual(b.height_cm, 51.0, places=6)
        self.assertLessEqual(math.dist(b.motion.mouth, cmd.mouth_mm), 1e-6)
        b.advance(0.3, cmd)
        self.assertEqual(b.cut_us, 200000)
        self.assertGreater(b.cloud.end, n)
        self.assertGreater(b.rotor()[1], 0)
        s = b.report()
        self.assertLess(s["max_material_relative"], 1e-6)
        self.assertLess(s["max_flow_relative"], 1e-6)
        self.assertAlmostEqual(s["pause_s"], 0.1)
        self.assertEqual(s["blood_ml"], 0.0)
        self.assertGreater(s["removed_mm3"], 0)
        self.assertFalse(s["cut_complete"])
        self.assertEqual(s["failure"], None)
        # No subsequent trial inherits the paused schedule.
        self.assertEqual(ChamberRun(self.tape).source.time_s[n], next_s)

    def test_pressure_loss_and_air_ingress_are_failures_not_exceptions(self):
        from drillbench.studio.hydraulics import Circuit

        cmd = Control(drill_stop=True, height_cm=0.0, valve=True, vacuum_mmhg=-120.0)
        b = ChamberRun(self.tape, circuit=Circuit(compliance=0.03))
        b.height_cm = 0.0
        b.fluid.pressure = 0.01
        b.advance(0.1, cmd)
        self.assertEqual(b.failure, "air_ingress")
        self.assertLess(b.time_s, 0.001)
        self.assertAlmostEqual(b.fluid.pressure, 0.0)
        self.assertLess(b.report()["max_flow_relative"], 1.0e-6)
        with self.assertRaises(ValueError):
            b.advance(0.2, cmd)
