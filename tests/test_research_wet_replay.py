"""The two Studio views must consume the same material and time as the policy API."""

import json
import unittest
from io import BytesIO
import base64
from functools import partial

import cv2 as cv
import numpy as np

from drillbench.scope.optics import Scope
from drillbench.studio.serve import pack
from drillbench.studio.wet import record, Experiment, TASK, ENGINE
from drillbench.studio.lavage import evaluate, policy
from drillbench.studio.wet_replay import WetReplay, markers, settlement
from drillbench.studio.mill_replay import surface, Trials


class WetReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tape = record(Experiment(width=0.0))
        result = evaluate(tape, partial(policy, "beside"), capture=True)
        cls.replay = WetReplay(result, "beside")
        cls.scope = Scope(material=False)

    def test_trace_holds_last_arm_but_continues_the_wash(self):
        r = self.replay
        data = json.loads(pack(r.overview))
        s = data["summary"]
        self.assertEqual((s["engine"], s["task"]), (ENGINE, TASK))
        self.assertAlmostEqual(s["elapsed_s"], 10.4)
        trace = data["trace"]
        self.assertEqual(len(trace), 105)
        self.assertEqual(trace[-1]["phase"], "wash")
        self.assertEqual(trace[-1]["step"], trace[-41]["step"])
        self.assertEqual(trace[0]["transmission_pct"], 100.0)
        self.assertGreater(trace[-1]["aspirated_ml"], trace[-41]["aspirated_ml"])
        self.assertAlmostEqual(trace[-1]["aspirated_ml"], 20.8, places=4)
        self.assertAlmostEqual(
            trace[-1]["suspended_mm3"], s["saline"]["mineral_mm3"]["suspended"]
        )
        for row, actual in zip(trace, r.run.trace):
            self.assertAlmostEqual(
                row["transmission_pct"], 100.0 * actual["transmission"]
            )

    def test_surface_markers_and_trails(self):
        r = self.replay
        t = r.trial
        count = 0
        for i in (0, 12, 26, 37, 55, 64, 89, 104):
            f = t.frames[min(i, len(t.frames) - 1)]
            snap = r.run.frames[i]
            original = f.field.copy()
            bone = surface(t.world.grid, f)
            top, coverage = settlement(r.run.source, snap, bone)
            self.assertTrue(np.isfinite(top[0]).all())
            np.testing.assert_array_equal(f.field, original)
            if i == 0:
                self.assertEqual(coverage.max(), 0.0)
            sample = markers(
                r.run.source, snap, t.world.grid, f, r.overview["trace"][i]["tip_mm"]
            )
            self.assertLessEqual(len(sample), 500)
            pkt = r.frame(i, self.scope)
            self.assertEqual(pkt["tick"], i)
            self.assertIn(94, [p["tag"] for p in pkt["geo"]])
            count += len(pkt["trails"])
            rgb = cv.imdecode(
                np.frombuffer(base64.b64decode(pkt["scope"]), np.uint8), cv.IMREAD_COLOR
            )
            self.assertEqual(rgb.shape, (720, 720, 3))
            self.assertGreater(float(rgb.std()), 15.0)
        self.assertGreater(count, 0)

    def test_deposits_never_enter_optical_integral(self):
        rgb = np.zeros((720, 720, 3), np.float32)
        from types import SimpleNamespace
        from drillbench.studio.veil import underwater
        from drillbench.studio.cloud import SUSPENDED, DEPOSITED, MINERAL, MARROW

        xyz = np.zeros((5, 3), np.float32)
        snap = SimpleNamespace(ids=np.arange(5), xyz=xyz, status=np.full(5, DEPOSITED))
        src = SimpleNamespace(
            phase=np.full(5, MINERAL),
            volume_mm3=np.full(5, 0.001),
            diameter_mm=np.full(5, 0.015),
        )

        def read():
            return underwater(
                src, snap, rgb, np.zeros((720, 720), np.float32), 1.0, self.scope.device
            )

        np.testing.assert_array_equal(read(), rgb)
        snap.status[:] = SUSPENDED
        mineral = read()
        self.assertGreater(mineral[360, 360, 0], 0.0)
        self.assertEqual(mineral[0, 0, 0], 0.0)
        src.phase[:] = MARROW
        self.assertFalse(np.array_equal(mineral, read()))

    def test_archive_ends_and_trace(self):
        bank = Trials()
        bank.cache["wet-narrow-beside"] = self.replay
        raw = bank.request(dict(op="mill-data", preset="wet-narrow-beside"))
        with np.load(BytesIO(raw), allow_pickle=False) as file:
            meta = json.loads(str(file["summary"]))
            self.assertEqual(meta["task"], TASK)
            self.assertEqual(len(file["fluid"]), 105)
            self.assertAlmostEqual(file["fluid"]["time_s"][-1], 10.4)
            self.assertAlmostEqual(file["fluid"]["aspirated_ml"][-1], 20.8, places=4)
            self.assertEqual(len(file["samples"]), len(self.replay.trial.samples))
            self.assertAlmostEqual(file["samples"]["time_s"][-1], 6.4)
            self.assertEqual(len(file["frame_tick"]), len(self.replay.trial.frames))


class AccessReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drillbench.studio.wet import irrigate
        from drillbench.studio.lavage import controller

        tape = irrigate(Experiment(width=0.0))
        progress = []
        run = evaluate(
            tape,
            controller("inside"),
            capture=True,
            progress=lambda done, total: progress.append((done, total)),
        )
        cls.progress = progress
        cls.replay = WetReplay(run, "inside")

    def test_motion_and_floor_use_measured_state(self):
        from drillbench.studio.lamina import TOP
        from drillbench.studio.wet import ACCESS_TASK, MIXED
        from drillbench.studio.mill_replay import WET

        self.assertEqual(WET["wet-sweep-inside"], ("sweep", "inside"))
        r = self.replay
        data = json.loads(pack(r.overview))
        s = data["summary"]
        self.assertEqual((s["task"], s["engine"]), (ACCESS_TASK, MIXED))
        self.assertEqual(s["policy"], "inside")
        self.assertEqual(s["mechanical_engine"], r.trial.summary["engine"])
        self.assertEqual(len(data["trace"]), len(r.trial.frames))
        self.assertEqual(self.progress, [(x + 1, 105) for x in range(105)])
        self.assertAlmostEqual(r.fluid["roof_mm3"][-1], s["saline"]["roof_mm3"])
        self.assertEqual(
            {e["kind"] for e in data["events"]}
            & {"inside", "withdraw", "suction", "park", "wash"},
            {"inside", "withdraw", "suction", "park", "wash"},
        )
        self.assertIsNone(data["fluid"]["floor_visible_pct"][0])
        self.assertAlmostEqual(
            data["fluid"]["floor_visible_pct"][-1],
            s["saline"]["end_floor_visible"] * 100,
        )
        self.assertEqual(r.fluid["floor_valid"].sum(), 41)
        self.assertTrue((r.fluid["mouth_mm"][:, 2] < 0).any())
        scope = Scope(material=False)
        rows = data["trace"]
        in_motion = next(
            i
            for i, x in enumerate(rows)
            if x["mouth_mm"] and x["goal_mm"] and x["mouth_mm"] != x["goal_mm"]
        )
        frame = r.frame(in_motion, scope)
        self.assertEqual(rows[in_motion]["mouth_world_mm"], frame["mouth"])
        np.testing.assert_allclose(
            frame["mouth"], np.array(rows[in_motion]["mouth_mm"]) + TOP
        )
        self.assertGreater(
            np.linalg.norm(frame["mouth"] - TOP - rows[in_motion]["goal_mm"]), 0.05
        )
        inside = next(e["frame"] for e in data["events"] if e["kind"] == "inside")
        count = 0
        for i in (inside, inside + 3, inside + 8, inside + 12):
            frame = r.frame(i, scope)
            self.assertTrue(frame["wet"])
            self.assertAlmostEqual(frame["fields"]["y_mm"], frame["mouth"][1])
            self.assertIn(94, [p["tag"] for p in frame["geo"]])
            count += len(frame["trails"])
            self.assertGreater(frame["sediment_vertices"], 0)
            self.assertAlmostEqual(
                rows[i]["floor_visible_pct"], r.run.trace[i]["floor_visible"] * 100
            )
            self.assertLessEqual(len(frame["grains"]), 420)
            self.assertTrue(all(len(g) == 5 for g in frame["grains"]))
        self.assertGreater(count, 0)

    def test_archive_supports_unobserved_and_real_zero_visibility(self):
        r = self.replay
        with np.load(BytesIO(r.data()), allow_pickle=False) as file:
            a = file["fluid"]
            self.assertEqual(a["time_s"][-1], r.run.trace[-1]["time_s"])
            for i, row in enumerate(r.run.trace):
                self.assertEqual(a["floor_valid"][i], row["floor_visible"] is not None)
                self.assertTrue(a["q1_valid"][i])
                self.assertAlmostEqual(a["transmission_q1"][i], row["transmission_q1"])
                if a["floor_valid"][i]:
                    self.assertAlmostEqual(
                        a["floor_visible_q1"][i], row["floor_visible_q1"]
                    )
                    self.assertAlmostEqual(a["floor_visible"][i], row["floor_visible"])
                if a["installed"][i]:
                    np.testing.assert_array_equal(a["mouth_mm"][i], row["mouth_mm"])
                if a["has_goal"][i]:
                    np.testing.assert_array_equal(
                        a["goal_mm"][i], row["action"]["mouth_mm"]
                    )
                self.assertAlmostEqual(a["flow_ml_min"][i], row["suction_ml_min"])
            self.assertAlmostEqual(a["time_s"][-1], file["samples"]["time_s"][-1])
            self.assertEqual(len(a), len(file["frame_tick"]))


class LiveReplayTest(unittest.TestCase):
    def test_least_recent_wet_trial_evicted_and_dry_trials_preserved(self):
        from types import SimpleNamespace

        b = Trials()
        names = [
            "wet-sweep-none",
            "wet-narrow-portal",
            "wet-narrow-beside",
            "wet-sweep-inside",
        ]
        for name in ["sweep", *names[:3]]:
            b.remember(name, SimpleNamespace(overview={"tag": name}))
        self.assertEqual(b.request(dict(op="mill", preset=names[0])), {"tag": names[0]})
        b.remember(names[3], SimpleNamespace(overview={}))
        self.assertEqual(set(b.cache), {"sweep", names[0], names[2], names[3]})

    def test_progress_is_observable_while_a_solve_owns_the_lab(self):
        from types import SimpleNamespace
        from threading import Lock
        from drillbench.studio.serve import Service

        b = Trials()
        name = "wet-sweep-inside"
        service = SimpleNamespace(
            milling=b, milling_lock=Lock(), store=None, check_inputs=lambda _: None
        )
        cmd = dict(op="mill-progress", preset=name)
        self.assertEqual(b.request(cmd), dict(done=0, total=0))
        with service.milling_lock:
            b.update(name, 7, 201)
            self.assertEqual(Service.request(service, cmd), dict(done=7, total=201))
        with self.assertRaises(ValueError):
            b.request(dict(op="mill-progress", preset="unrecognised"))
