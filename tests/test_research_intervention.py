"""Intervention timing, causal visibility and evidence for a synthetic L4 trial."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from drillbench.studio.cli import main
from drillbench.studio.core import Runtime
from drillbench.studio.intervention import decide, evaluate
from drillbench.studio.rig import Rig
from drillbench.studio.sdk import Bench


def document(p, i=0):
    return dict(project=p, index=i, tick=0, compare=0)


class Interventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Runtime()
        cls.p = cls.e.open("005", "rig_access", 1)

    def test_decision_uses_policy_observation_and_already_queued_motion(self):
        a = Bench().reset("005")
        a.update(
            position_mm=[0, 0, 24.7],
            commanded_mm=[0, 0, 24.7],
            planned_plane=22.0,
            tool_radius_mm=1.65,
            tool_aspect=1.0,
            bound_mm=0.5,
            lag_ms=100,
            queued="hold",
        )
        self.assertIsNone(decide(a, "drill", "clearance"))
        a["queued"] = "drill"
        reason = decide(a, "drill", "clearance")
        self.assertAlmostEqual(reason["budget_mm"], -0.25)
        self.assertEqual(reason["reasons"], ["clearance"])
        a.update(peak_n=1, load_limit_n=1)
        self.assertEqual(decide(a, "drill", "either")["reasons"], ["clearance", "load"])
        self.assertIsNone(decide(a, "lift", "either"))
        a.update(queued="hold", bound_mm=0.0, tool_aspect=1.3)
        self.assertIsNone(decide(a, "drill", "clearance"))
        a["bound_mm"] = 0.3
        self.assertIsNotNone(decide(a, "drill", "clearance"))

    def test_manual_retract_keeps_command_in_flight(self):
        result = evaluate(self.e, document(self.p), at=30)
        a, b = result["original"], result["alternative"]
        doc = result["document"]
        self.assertEqual((doc["index"], doc["compare"], doc["tick"]), (1, 0, 30))
        self.assertEqual(len(self.p["paths"]), 1)
        self.assertEqual(doc["project"]["paths"][1]["action"], "lift")
        self.assertEqual(result["report"]["outcome"], "prevented")
        self.assertAlmostEqual(result["report"]["response"]["applies_s"], 3.1)
        self.assertGreater(result["report"]["response"]["further_advance_mm"], 0.25)
        for k in ("tip_mm", "clearance_mm", "rotor", "applied", "cut_mm3"):
            np.testing.assert_array_equal(a[k][:1551], b[k][:1551])
        self.assertEqual(b["request"][1501], "lift")
        self.assertEqual(b["applied"][1501], "drill")
        self.assertEqual(b["applied"][1551], "lift")
        self.assertGreater(result["report"]["coverage_lost_pct_points"], 0.0)
        self.assertTrue(result["report"]["before"]["violation"])
        self.assertFalse(result["report"]["after"]["violation"])

    def test_crossing_during_pending_request_even_with_zero_spill(self):
        result = evaluate(self.e, document(self.p), at=39)
        r = result["report"]
        self.assertFalse(r["response"]["occurred_before_request"])
        self.assertTrue(r["response"]["occurred_in_queue"])
        self.assertAlmostEqual(r["after"]["first_event_s"], 3.942)
        self.assertEqual(r["after"]["spill_mm3"], 0.0)
        self.assertFalse(r["after"]["qualified"])
        self.assertEqual(r["outcome"], "persisted")

    def test_last_interval_and_already_crossed(self):
        for at in [True, -1, 105, 1.5]:
            with self.assertRaises(ValueError):
                evaluate(self.e, document(self.p), at=at)
        result = evaluate(self.e, document(self.p), at=104)
        response = result["report"]["response"]
        self.assertIsNone(response["applies_s"])
        self.assertTrue(response["occurred_before_request"])
        self.assertEqual(result["report"]["outcome"], "persisted")
        np.testing.assert_array_equal(
            result["original"]["tip_mm"], result["alternative"]["tip_mm"]
        )

    def test_no_descent_emits_no_branch_and_underestimated_bound_is_flagged(self):
        p = self.e.record("005", 0, Rig(bias=-1, uncertainty=0.1), ["hold"] * 105)
        pair = evaluate(self.e, document(p))
        self.assertFalse(pair["report"]["bound_contains_bias"])
        self.assertIsNone(pair["report"]["decision"])
        self.assertEqual(pair["report"]["outcome"], "unchanged")
        self.assertEqual(len(pair["document"]["project"]["paths"]), 1)
        self.assertEqual(pair["report"]["before"], pair["report"]["after"])

    def test_cli_selected_branch_roundtrip(self):
        p = self.e.fork(self.p, 0, 0, 1, "hold")
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            source = root / "source.json"
            source.write_text(json.dumps(document(p, 1)))
            out = root / "analysis"
            self.assertEqual(
                main(
                    ["intervene", str(source), "--rule", "clearance", "--out", str(out)]
                ),
                0,
            )
            evidence = json.loads((out / "intervention.json").read_text())
            self.assertEqual(evidence["outcome"], "prevented")
            self.assertEqual(evidence["decision"]["reasons"], ["clearance"])
            self.assertGreaterEqual(evidence["decision"]["tick"], 1)
            self.assertEqual(len((out / "paired.csv").read_text().splitlines()), 5252)
            doc = json.loads((out / "project.json").read_text())
            self.assertEqual(doc["compare"], 1)
            self.assertEqual(doc["index"], 2)
            self.assertEqual(self.e.trace(doc["project"], 2)[-1]["command"], "lift")
            self.assertEqual(main(["replay", str(out / "project.json")]), 0)
