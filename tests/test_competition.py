"""Submission protocol, exact action replay, shared ranks, failure denominators."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from drillbench.studio.catalog import Catalog
from drillbench.studio.core import Runtime, score
from drillbench.studio.rig import Rig
from drillbench.studio.competition import (
    PROTOCOLS,
    protocol,
    baseline_spec,
    tasks,
    clean,
    entry_spec,
    leaderboard,
    submission,
)
from drillbench.studio.jobs import execute


class Competition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Runtime()
        cls.p = cls.engine.open("005", "rig_goal", 0)
        cls.tape = [r["request"] for r in cls.engine.trace(cls.p, 0)[1:]]

    def test_project_from_commands(self):
        e = self.engine
        p = e.record("005", 0, Rig(), self.tape)
        self.assertEqual(p["format"], "drillbench.project/2")
        self.assertEqual(p["policy"], "recorded")
        self.assertEqual(self.p["paths"], p["paths"])
        self.assertNotEqual(self.p["setup"], p["setup"])
        self.assertEqual(e.trace(p, 0), e.trace(self.p, 0))
        for bad in (
            [],
            self.tape[:-1],
            self.tape + ["lift"],
            ["bad"] * 105,
            ["hold"] * 104 + [True],
        ):
            with self.assertRaises(ValueError):
                e.record("005", 0, Rig(), bad)
        q = copy.deepcopy(p)
        q["tape"][1] = "hold"
        with self.assertRaises(ValueError):
            e.validate(q)
        child = e.fork(p, 0, 0, 50, "hold")
        self.assertEqual(score(e.trace(child, 1))["cut"], 0)
        self.assertEqual(
            Runtime().seek(json.loads(json.dumps(p)), 0, 40).record()["cut"],
            e.trace(self.p, 0)[40]["cut"],
        )

    def test_requires_exact_protocol(self):
        p = protocol("quick")
        cases = p["trials"]
        self.assertEqual(len(cases), 4)
        self.assertGreater(len(protocol("stress")["trials"]), len(cases))
        bundle = submission("quick", "controller 1", [["hold"] * 105 for _ in cases])
        self.assertEqual(entry_spec(bundle)["protocol"], "quick")
        for change in (
            {"score": 100},
            {"protocol": "stress"},
            {"fingerprint": "stale"},
            {"rollouts": bundle["rollouts"][:-1]},
            {"rollouts": bundle["rollouts"][::-1]},
            {"agent": ""},
        ):
            with self.assertRaises(ValueError):
                entry_spec({**bundle, **change})
        self.assertEqual(set(PROTOCOLS), {"quick", "stress", "precision"})

    def test_new_protocol_has_independent_plane_criterion(self):
        high = protocol("precision")
        stress = protocol("stress")
        self.assertEqual(high["trials"], stress["trials"])
        self.assertNotEqual(high["fingerprint"], stress["fingerprint"])
        self.assertEqual(high["score_rule"], "measured-clearance/1")
        spec = baseline_spec("precision", "rig_goal")
        row = execute(self.engine, dict(slot=0, **tasks(spec)[0]))
        m = row["score"]
        self.assertTrue(m["complete"])
        self.assertEqual(m["spill"], 0)
        self.assertLess(m["min_tool_clearance_mm"], 0)
        self.assertFalse(clean(m))
        self.assertIsNotNone(m["first_crossing_s"])
        self.assertEqual(m["sample_hz"], 500)
        self.assertTrue(
            clean(
                execute(
                    self.engine,
                    dict(slot=0, **tasks(baseline_spec("stress", "rig_goal"))[0]),
                )["score"]
            )
        )

    def test_full_replay_and_pending(self):
        with tempfile.TemporaryDirectory() as td:
            s = Catalog(Path(td) / "workspace.db")
            entry = submission(
                "quick", "external-v1", [["hold"] * 105 for _ in range(4)]
            )
            k = s.submit("Example", entry_spec(entry))["id"]
            self.assertEqual(leaderboard([s.study(k)], "quick"), [])
            for _ in range(4):
                task = s.claim()
                self.assertTrue(s.finish(task, execute(self.engine, task)))
            d = s.study(k)
            self.assertEqual(d["errors"], 0)
            self.assertEqual(d["results"][0]["project"]["policy"], "recorded")
            rows = leaderboard([d], "quick")
            self.assertEqual(rows[0]["agent"], "external-v1")
            self.assertEqual(rows[0]["rank"], 1)
            self.assertEqual(rows[0]["success"], 0)
            self.assertEqual(rows[0]["abandoned"], 4)
            self.assertEqual(rows[0]["score"], 0)
            self.assertEqual(leaderboard([d], "stress"), [])
            # Aggregation fixtures to exercise ties and a missing result.
            d2 = copy.deepcopy(d)
            d2["id"] = "2" * 32
            d2["spec"]["agent"] = "independent"
            self.assertEqual([r["rank"] for r in leaderboard([d, d2], "quick")], [1, 1])
            d2["results"][0].update(error="integration", score=None)
            d2["errors"] = 1
            self.assertEqual(
                [r["errors"] for r in leaderboard([d, d2], "quick")], [0, 1]
            )
            d2["results"].pop()
            self.assertEqual(leaderboard([d2], "quick"), [])
