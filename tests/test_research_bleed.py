"""The reference controllers see RGB and measured fluids, never injury state."""

import unittest
import math
from dataclasses import fields, replace, asdict
import numpy as np

from drillbench.studio.wet import irrigate, Experiment
from drillbench.studio.bleed import (
    Observation,
    Control,
    Lesion,
    Entry,
    reference,
    hydrate,
)
from drillbench.studio.cannula import PORTAL


def clear(**kw):
    return replace(
        Observation(0.0, (1.0, 1.0, 1.0), 170.0, 170.0, 0.0, None, PORTAL, 50.0, False),
        **kw,
    )


class Controllers(unittest.TestCase):
    def test_fixed_suction_program_is_independent_of_blood_and_sensor(self):
        quiet = reference("sweep", vacuum=-40)
        red = reference("sweep", vacuum=-40)
        for i in range(200):
            a = clear(time_s=i / 10)
            b = replace(a, transmission_rgb=(0.8, 0.04, 0.01), pressure_mmhg=21.0)
            self.assertEqual(quiet(a), red(b))
        for name in ["narrow", "sweep"]:
            a = reference(name, vacuum=0)(clear())
            self.assertTrue(a.valve)
            self.assertEqual(a.vacuum_mmhg, 0.0)
            self.assertFalse(reference(name, vacuum=None)(clear()).valve)
        self.assertLess(
            min(
                reference("sweep", vacuum=0)(clear(time_s=i / 10)).mouth_mm[2]
                for i in range(200)
            ),
            0,
        )
        with self.assertRaises(ValueError):
            reference("unknown", vacuum=-40)

    def test_reference_responds_to_persistent_red_and_disabled_sensor(self):
        for pressure in (None, 25.0):
            policy = reference("sweep", respond=True)
            a = clear(pressure_mmhg=pressure)
            self.assertTrue(policy(a).valve)
            b = replace(a, transmission_rgb=(0.8, 0.04, 0.01), time_s=0.1)
            c = policy(b)
            self.assertFalse(c.valve)
            self.assertTrue(c.drill_stop)
            self.assertFalse(c.hemostasis)
            self.assertEqual(c.height_cm, 60)
            self.assertTrue(policy(replace(b, time_s=5.0, height_cm=60.0)).hemostasis)
            self.assertFalse(
                reference("sweep", respond=True)(
                    replace(b, transmission_rgb=(0.1,) * 3)
                ).hemostasis
            )

    def test_recovery_requires_an_uninterrupted_300ms_after_clearance(self):
        from drillbench.studio.bleed import interval

        t = np.arange(10) / 10
        v = [1.0, 1.0, 0.89, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.assertAlmostEqual(interval(t, v, 0.1, 0.15), 0.2)
        self.assertIsNone(interval(t, v, 0.1, None))
        self.assertIsNone(interval(t, v, 0.1, 0.7))
        self.assertIsNone(interval(t, [None] * 10, 0.1, 0.15))


class Access(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape = irrigate(Experiment(width=0.0), capture=False)

    def test_equal_early_observations_hide_source_and_resistance(self):
        observations = []
        for lesion in (Lesion(8.3, resistance=5.0), Lesion(49.1, resistance=12.0)):
            s = Entry(self.tape, lesion=lesion, sensor=False)
            obs = s.step(Control(drill_stop=True, valve=True, vacuum_mmhg=-80.0))
            self.assertEqual(s.bath.tick(), 0)
            self.assertIsNone(obs.pressure_mmhg)
            self.assertEqual(obs.transmission_rgb, (1.0, 1.0, 1.0))
            self.assertGreater(obs.inlet_ml_min, 170.0)
            for q in (obs.inlet_ml_min, obs.portal_ml_min, obs.suction_ml_min):
                self.assertEqual(q % 5.0, 0.0)
            self.assertNotEqual(
                obs.portal_ml_min * s.bath.fluid.circuit.r_out, s.bath.fluid.pressure
            )
            observations.append(obs)
        self.assertEqual(observations[0], observations[1])
        self.assertEqual(
            set(asdict(observations[0])), {x.name for x in fields(Observation)}
        )
        self.assertFalse(
            any(
                "source" in k or "vein" in k or "resistance" in k
                for k in asdict(observations[0])
            )
        )

    def test_hemostasis_is_terminal_no_future_cut_and_sensor_optional(self):
        b = Entry(self.tape, sensor=True)
        o = b.observe()
        self.assertTrue(math.isfinite(o.pressure_mmhg))
        b.step(Control(hemostasis=True))
        self.assertTrue(b.done)
        self.assertEqual(b.bath.time_s, 0.0)
        self.assertEqual(b.bath.report()["blood_ml"], 0.0)
        with self.assertRaises(ValueError):
            b.step(Control())

    def test_exported_rows_keep_distinct_rgb_and_exclude_unissued_motion(self):
        run = hydrate(
            self.tape, lambda o: Control(hemostasis=o.time_s >= 0.1), capture=True
        )
        self.assertEqual(len(run.frames), 2)
        self.assertEqual(len(run.trace), 2)
        self.assertEqual(run.summary["time_s"], 0.1)
        self.assertFalse(run.summary["cut_complete"])
        self.assertEqual(run.summary["hemostasis_s"], 0.1)
        self.assertEqual(run.frames[-1].blood.shape[0], 51)
        self.assertEqual(run.frames[-1].pitch_mm, 1 / 3)
        row = run.trace[-1]
        self.assertEqual(row["field"]["combined"], row["field"]["dust"])
        self.assertEqual(row["field"]["blood"], (1.0, 1.0, 1.0))
        self.assertEqual(len(row["field"]["dust"]), 3)
        self.assertAlmostEqual(row["transmission"], row["field"]["combined"][1])


class Comparison(unittest.TestCase):
    def test_locked_matrix_and_pressure_extrapolation(self):
        from scripts.research.bleed_study import design, SOURCES, VACUUM
        from drillbench.studio.hydraulics import Circuit, Supply, Bleeding

        cases = list(design())
        self.assertEqual(len(cases), 35)
        self.assertEqual(len(set(c.key for c in cases)), len(cases))
        for p in SOURCES:
            commands = [
                c.vacuum
                for c in cases
                if c.path == "sweep"
                and c.pressure == p
                and not c.respond
                and c.compliance == 0.1
                and c.k == 0.0001
                and not c.repeat
            ]
            self.assertEqual(tuple(commands), VACUUM)
        c = Circuit()
        source = Bleeding(49.1, 0, 0.1)
        self.assertGreater(source.flows(37.0)[1], 1.0)
        target = c.steady(Supply(height_cm=60.0), source)
        self.assertGreater(target.blood, 0.0)
        self.assertLess(target.pressure_mmhg, 37.0)
        low = Bleeding(8.3, 0, 0.1)
        for pv in VACUUM:
            self.assertEqual(c.steady(Supply(vacuum_mmhg=pv), low).blood, 0.0)
        self.assertGreater(c.steady(Supply(height_cm=5.0), low).blood, 0.0)
