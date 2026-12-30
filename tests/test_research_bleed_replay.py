"""Post-run pressure and blood traces must agree with the hidden physical state."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch

import numpy as np

from drillbench.scope.optics import Scope
from drillbench.studio.bleed import hydrate, reference
from drillbench.studio.bleed_replay import BleedReplay
from drillbench.studio.mill_replay import Trials, WET
from drillbench.studio.perfusion import PRESSURE, TASK
from drillbench.studio.serve import pack
from drillbench.studio.wet import irrigate, Experiment


class PressureReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tape = irrigate(Experiment(width=0.0))
        cls.case = hydrate(tape, reference("narrow", vacuum=-80.0), capture=True)
        cls.replay = BleedReplay(cls.case, "bleed")

    def test_pressure_and_source_are_post_run_only(self):
        info = json.loads(pack(self.replay.overview))
        s = info["summary"]
        self.assertEqual(s["task"], TASK)
        self.assertEqual(s["saline"]["lesion"]["pressure_mmhg"], 28.0)
        self.assertEqual(s["saline"]["alarm_mmhg"], PRESSURE)
        self.assertFalse(s["saline"]["sensor"])
        self.assertNotIn("alarm_mmhg", self.case.summary)
        self.assertEqual(len(info["trace"]), len(self.case.trace))
        events = {e["kind"]: e["time_s"] for e in info["events"]}
        self.assertTrue(
            {"bleeding", "vein", "park", "inside", "suction"} <= set(events)
        )
        self.assertLess(events["bleeding"], events["vein"])
        self.assertGreaterEqual(events["vein"], s["saline"]["first_vein_s"])
        self.assertLess(events["vein"] - s["saline"]["first_vein_s"], 0.101)
        for i, row in enumerate(self.case.trace):
            self.assertIsNone(row["observation"]["pressure_mmhg"])
            self.assertNotIn("lesion", row["observation"])
            for k in [
                "pressure_mmhg",
                "blood_ml",
                "blood_ml_min",
                "seal_mn",
                "inlet_ml_min",
            ]:
                self.assertEqual(info["trace"][i][k], row[k])
                self.assertEqual(info["fluid"][k][i], row[k])
            self.assertAlmostEqual(
                info["trace"][i]["blood_pct"], 100 * row["field"]["blood"][1]
            )
            self.assertAlmostEqual(
                info["trace"][i]["transmission_pct"], 100 * row["field"]["combined"][1]
            )
        self.assertLess(min(info["fluid"]["blood_pct"]), 95)
        self.assertGreater(max(info["fluid"]["inlet_ml_min"]), 250)

    def test_export_keeps_controls_separate_from_measured_flow_and_rgb(self):
        with np.load(BytesIO(self.replay.data()), allow_pickle=False) as z:
            rows = z["fluid"]
            self.assertNotIn("strength_ml_min", rows.dtype.names)
            np.testing.assert_array_equal(rows["tick"], z["frame_tick"])
            self.assertEqual(len(rows), 105)
            self.assertFalse(rows["on"][0])
            self.assertTrue(np.all(rows["on"][1:]))
            self.assertTrue(np.all(rows["vacuum_mmhg"][1:] == -80))
            self.assertGreater(np.ptp(rows["flow_ml_min"]), 100)
            for a, b in zip(rows, self.case.trace, strict=True):
                self.assertEqual(a["blood_ml"], b["blood_ml"])
                self.assertEqual(a["flow_ml_min"], b["suction_ml_min"])
                self.assertEqual(a["transmission_q1"], b["field_q1"]["combined"][1])
                self.assertTrue(a["q1_valid"])
                for name in ["field", "floor", "field_q1", "floor_q1"]:
                    if b[name] is not None:
                        for k in ["dust", "blood", "combined"]:
                            np.testing.assert_array_equal(
                                a[f"{name}_{k}_rgb"], b[name][k]
                            )
                    else:
                        self.assertFalse(a["floor_valid"])

    def test_blood_grid_reaches_scope_without_changing_measurements(self):
        from drillbench.studio import wet_replay

        i = int(np.argmin(self.replay.fluid["field_blood_rgb"][:, 1]))
        snap = self.case.frames[i]
        self.assertGreater(snap.blood.max(), 0)
        self.assertEqual(snap.pitch_mm, 1 / 3)
        snapshot = snap.blood.copy()
        with patch.object(
            wet_replay, "underwater", wraps=wet_replay.underwater
        ) as render:
            p = self.replay.frame(i, Scope(material=False))
            self.assertIs(render.call_args.args[1], snap)
        self.assertTrue(p["wet"])
        np.testing.assert_array_equal(snap.blood, snapshot)

    def test_both_valve_states_use_bounded_wet_cache_and_shared_tape(self):
        bank = Trials()
        bank.tapes["sweep"] = self.case.tape
        for key, valve in (("wet-sweep-bleed", True), ("wet-sweep-closed", False)):
            self.assertEqual(WET[key][0], "sweep")
            with patch(
                "drillbench.studio.bleed.hydrate", return_value=self.case
            ) as trial:
                bank.request(dict(op="mill", preset=key))
                self.assertIs(trial.call_args.args[0], self.case.tape)
                self.assertEqual(trial.call_args.args[1].setting.valve, valve)
                self.assertTrue(trial.call_args.kwargs["capture"])
            self.assertIn(key, bank.cache)
