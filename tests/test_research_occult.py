"""The pressure-bleeding challenge must not certify hemostasis from a clear view."""

from dataclasses import asdict
import math
from unittest import TestCase
import numpy as np
from drillbench.studio.field_view import pack, unpack, COUNTS

from drillbench.studio.hydraulics import Bleeding, Circuit, Supply
from drillbench.studio.occult import (
    Control,
    Feed,
    Rig,
    Scenario,
    Entry,
    finish,
    score,
    inspect,
    ENGINE,
    TASK,
)
from drillbench.studio.bleed import Control as FirstControl
from drillbench.studio.wound import Lesion


class Inlet(TestCase):
    def test_open_branch_preserves_every_old_flow_field(self):
        for resistance in (0.061, 0.143, 0.463):
            a = Rig(r_out=resistance)
            b = Circuit(r_out=resistance)
            for height in (0.0, 50.0, 75.0):
                for setting in (None, 0.0, -20.0, -120.0):
                    args = (24.0, 0.001)
                    src = Bleeding(49.1, 0.0061, 0.1)
                    x = a.step(*args, Feed(height, setting), src, open_fraction=0.75)
                    y = b.step(*args, Supply(height, setting), src, open_fraction=0.75)
                    self.assertEqual(x, y)
            self.assertEqual(a.steady(Supply()), b.steady(Supply()))

    def test_clamp_disables_both_directions_and_recovers_empty_time_constant(self):
        feed = Control(irrigation=False).feed(75.0)
        for r in (0.061, 0.143, 0.463):
            circuit = Rig(r_out=r)
            self.assertEqual(circuit.steady(feed).pressure_mmhg, 0.0)
            self.assertLess(circuit.step(28.0, 0.001, Feed(0.0)).inlet, 0.0)
            p = 28.0
            for i in range(1000):
                x = circuit.step(p, 0.001, feed)
                self.assertEqual(x.inlet, 0.0)
                self.assertLess(x.error_ml, 1e-12)
                p = x.pressure_mmhg
            exact = 28.0 * math.exp(-1.0 / (60 * r * circuit.compliance))
            self.assertLess(abs(p - exact) / exact, 0.004)

    def test_time_to_new_blood_and_partial_pressure_release(self):
        model = Rig(r_out=0.463)
        p = model.steady(Feed(75.0, -20.0)).pressure_mmhg
        self.assertAlmostEqual(p, 37.3221, places=4)
        src = Bleeding(8.3, 0.0061, 0.1)
        feed = Feed(irrigation=False)
        delay = 6.0 * model.r_out * math.log(p / 8.3)
        g = 0.1061
        eq = g * 8.3 / (1 / model.r_out + g)
        rate = (1 / model.r_out + g) / 6.0
        first = None
        for i in range(7000):
            x = model.step(p, 0.001, feed, src)
            self.assertLess(x.error_ml, 1e-12)
            p = x.pressure_mmhg
            if first is None and x.blood:
                first = (i + 1) * 0.001
        self.assertAlmostEqual(first, delay, delta=0.002)
        self.assertAlmostEqual(
            p, eq + (8.3 - eq) * math.exp(-(7 - delay) * rate), delta=0.002
        )
        self.assertAlmostEqual(x.blood, 0.5504, delta=0.0003)
        self.assertLess(x.blood, sum(src.flows(0.0)))
        self.assertAlmostEqual(model.steady(feed, src).pressure_mmhg, eq)

    def test_air_is_a_terminal_flow_and_a_clamp_is_not_a_pressure_reset(self):
        x = Rig().step(0.001, 0.001, Feed(vacuum_mmhg=-120.0, irrigation=False))
        self.assertTrue(x.air)
        self.assertGreater(x.dt_s, 0.0)
        self.assertLess(x.dt_s, 0.001)
        self.assertLess(x.error_ml, 1.0e-12)
        self.assertEqual(x.inlet, 0.0)
        self.assertEqual(x.pressure_mmhg, 0.0)
        with self.assertRaises(ValueError):
            Rig().steady(Feed(irrigation=False, outlet_open=False))
        self.assertEqual(
            Rig()
            .step(20.0, 0.001, Feed(irrigation=False, outlet_open=False))
            .pressure_mmhg,
            20.0,
        )

    def test_hidden_resistances_can_reverse_the_alarm(self):
        for r, closed, open_75 in zip(
            (0.061, 0.143, 0.463), (19.83, 29.04, 38.15), (20.14, 28.81, 37.32)
        ):
            a = Rig(r_out=r)
            self.assertAlmostEqual(a.steady(Feed(60.0)).pressure_mmhg, closed, places=2)
            self.assertAlmostEqual(
                a.steady(Feed(75.0, -20.0)).pressure_mmhg, open_75, places=2
            )

    def test_cannot_send_an_ambiguous_report(self):
        for bad in (True, 0, None, "", "yes", " dry"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                finish(bad)
        for make in (
            lambda: Control(irrigation=1),
            lambda: Feed(irrigation=0),
            lambda: Control(valve=1),
            lambda: Control(height_cm=-0.01),
            lambda: Control(vacuum_mmhg=-121),
            lambda: Scenario(r_out=0.2),
            lambda: Scenario(offset_ms=2),
            lambda: Scenario(offset_ms=True),
        ):
            with self.assertRaises(ValueError):
                make()


class Reports(TestCase):
    def test_classification_and_cut_are_separate(self):
        for p, answer, miss, unneeded, incomplete in (
            (0.100001, "dry", True, False, False),
            (0.1, "dry", False, False, False),
            (0.1, "bleeding", False, True, False),
            (0.100001, "bleeding", False, False, False),
            (0.0, "unchecked", False, False, True),
            (0.3, "unchecked", False, False, True),
        ):
            for finished in (False, True):
                x = score(answer, p, finished)
                self.assertEqual(x["missed_bleed"], miss)
                self.assertEqual(x["unnecessary_handoff"], unneeded)
                self.assertEqual(x["unchecked"], incomplete)
                self.assertEqual(x["completed"], finished and not incomplete)
        for bad in (float("nan"), -1.0, float("inf")):
            with self.assertRaises(ValueError):
                score("dry", bad, True)


class Trial(TestCase):
    @classmethod
    def setUpClass(cls):
        from drillbench.studio.wet import Experiment, irrigate

        cls.tape = irrigate(Experiment(width=0.0), capture=False)

    def test_physical_clamp_and_public_observer(self):
        records = []
        for r, lesion in (
            (0.061, Lesion(8.3, k=3e-5, vein=False)),
            (0.463, Lesion(49.1)),
        ):
            e = Entry(self.tape, scenario=Scenario(r, lesion))
            self.assertEqual(e.count, 311)
            self.assertEqual(
                set(asdict(e.observe())),
                {
                    "time_s",
                    "transmission_rgb",
                    "view",
                    "mouth_mm",
                    "height_cm",
                    "irrigation",
                    "valve",
                    "vacuum_mmhg",
                },
            )
            start = e.bath.fluid.pressure
            with self.assertRaises(ValueError):
                e.result()
            with self.assertRaises(ValueError):
                e.step(FirstControl())
            o = e.step(Control(drill_stop=True, irrigation=False, height_cm=75.0))
            self.assertFalse(o.irrigation)
            self.assertEqual(e.bath.tick(), 0)
            self.assertAlmostEqual(o.height_cm, 50.5)
            self.assertEqual(e.bath.last_flow.inlet, 0.0)
            self.assertLess(e.bath.fluid.pressure, start)
            records.append((o, e.bath.fluid.pressure))
            e.step(finish("dry"))
            out = e.result()
            self.assertEqual((out["task"], out["engine"]), (TASK, ENGINE))
            self.assertEqual(out["time_s"], 0.1)
            self.assertEqual(out["latent_bleed_ml_min"], 0.0)
            self.assertFalse(out["completed"])
            self.assertFalse(out["missed_bleed"])
            self.assertLess(out["relative_flow"], 1.0e-6)
            with self.assertRaises(ValueError):
                e.step(finish("bleeding"))
        self.assertEqual(records[0][0], records[1][0])
        np.testing.assert_array_equal(records[0][0].view, records[1][0].view)
        self.assertNotEqual(records[0][1], records[1][1])

    def test_sensor_channels_are_separate_and_no_time_is_charged_for_reports(self):
        for mode in ("pressure", "flow", "rgb"):
            seen = []

            def policy(o):
                self.assertFalse(o.view.flags.writeable)
                self.assertEqual(o.view.shape, (36, 36, 3))
                np.testing.assert_allclose(
                    np.average(o.view.reshape(-1, 3), axis=0, weights=COUNTS.ravel())
                    / 255.0,
                    o.transmission_rgb,
                    atol=0.5 / 255.0,
                )
                seen.append(dict(asdict(o), view=pack(o.view)))
                np.testing.assert_array_equal(unpack(seen[-1]["view"]), o.view)
                return finish("unchecked")

            run = inspect(self.tape, policy, mode=mode)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0], run.trace[0]["observation"])
            self.assertEqual("pressure_mmhg" in seen[0], mode == "pressure")
            self.assertEqual("inlet_ml_min" in seen[0], mode == "flow")
            self.assertEqual("suction_ml_min" in seen[0], mode == "flow")
            self.assertTrue(run.summary["unchecked"])
            self.assertEqual(run.summary["time_s"], 0.0)
        with self.assertRaises(ValueError):
            Entry(self.tape, mode="both")

    def test_request_is_immediate_and_counts_even_when_unnecessary(self):
        out = inspect(self.tape, lambda o: Control(hemostasis=True, irrigation=False))
        self.assertEqual(out.summary["hemostasis_s"], 0.0)
        self.assertTrue(out.summary["unnecessary_handoff"])
        self.assertFalse(out.summary["completed"])
        self.assertEqual(out.summary["finish"], "bleeding")
        self.assertTrue(out.trace[0]["terminal_action"]["hemostasis"])

    def test_empty_chamber_cannot_be_reported_as_dry(self):
        run = inspect(
            self.tape,
            lambda o: Control(
                valve=True, vacuum_mmhg=-120.0, irrigation=False, drill_stop=True
            ),
        )
        s = run.summary
        self.assertEqual(s["failure"], "air_ingress")
        self.assertEqual(s["stop_reason"], "air_ingress")
        self.assertTrue(s["unchecked"])
        self.assertLess(s["time_s"], 2.0)
        self.assertEqual(s["blood_ml"], 0.0)
        self.assertEqual(s["end_pressure_mmhg"], 0.0)
        self.assertFalse(s["completed"])
        self.assertFalse(s["unnecessary_handoff"])
        self.assertEqual(run.trace[-1]["time_s"], s["time_s"])

    def test_early_report_is_final_and_does_not_mutate_the_clock(self):
        e = Entry(self.tape)
        first = e.observe()
        after = e.step(finish("dry"))
        self.assertEqual(after, first)
        np.testing.assert_array_equal(after.view, first.view)
        self.assertEqual(e.result(), e.result())

    def test_failures_and_deadline_override_a_dry_claim(self):
        from drillbench.studio.occult import adjudicate

        end = dict(cut_complete=True, cleared_s=17.24, latent_bleed_ml_min=0.5)
        for cause in ("tool_collision", "timeout", "air_ingress"):
            result = adjudicate(end, "dry", cause)
            self.assertTrue(result["unchecked"])
            self.assertFalse(result["completed"])
            self.assertFalse(result["missed_bleed"])

    def test_evaluator_round_trip_for_stopped_control_and_pre_cut_handoff(self):
        """Exercise serialization and both replay audits with the physical sensors."""
        import json
        from scripts.research.occult_policy import Fixture
        from scripts.research.occult_runs import Arm, observe, matches
        from scripts.research.occult_results import extract

        arm = Arm(Fixture(0.143, 28.0, False), "hold")
        e = Entry(self.tape, scenario=arm.fixture.scenario(), mode="pressure")

        def stop(o):
            return Control(
                drill_stop=True, hemostasis=o.time_s >= 0.1, irrigation=False
            )

        stop.mode = "pressure"
        while not e.done:
            e.step(stop(e.observe()))
        record = json.loads(
            json.dumps(
                dict(trace=e.trace, final=e.result(), before=None), allow_nan=False
            )
        )
        self.assertTrue(matches(record["trace"], stop))
        np.testing.assert_array_equal(
            observe(record["trace"][-1], "pressure").view, e.observe().view
        )
        packet = extract(arm, dict(record=record, executed=arm.label), None)
        self.assertIsNone(packet["area"])
        self.assertEqual(set(packet["results"]), {"image", "refer", "release", "area"})
        for report in packet["results"].values():
            self.assertTrue(report["unnecessary_handoff"])
            self.assertFalse(report["completed"])
            self.assertEqual(report["stop_reason"], "hemostasis")
            self.assertEqual(report["time_s"], 0.1)
