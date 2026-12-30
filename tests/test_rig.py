"""Design changes must alter the same geometry used for contact and scoring."""

import json
import unittest
import numpy as np

from drillbench.atlas.env import Lab, HOME
from drillbench.navigation.fixtures import bone
from drillbench.studio.core import Runtime, score
from drillbench.studio.rig import Rig, RigWorld, inspect_rig, motion_plan


class BenchRig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(bone)
        cls.engine = Runtime()

    def test_settings_are_bounded(self):
        self.assertEqual(Rig.from_json(Rig().data()), Rig())
        for patch in (
            {"tilt_x": True},
            {"offset_y": float("nan")},
            {"tcp": 500},
            {"shape": "foo"},
            {"base_x": {}},
            {"speed": 1},
            {"probe": -1},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                Rig.from_json({**Rig().data(), **patch})
        for bad in (None, [], {"tcp": 215}):
            with self.assertRaises(ValueError):
                Rig.from_json(bad)

    def test_move_base_and_tcp_preserves_target(self):
        rig = Rig(base_x=55, base_y=40, base_z=18, yaw=11, tcp=233)
        a = RigWorld(self.lab, "005", Rig())
        b = RigWorld(self.lab, "005", rig)
        self.assertLess(np.linalg.norm(a.arm.tip - HOME), 1e-4)
        self.assertLess(np.linalg.norm(b.arm.tip - HOME), 1e-4)
        self.assertGreater(np.linalg.norm(a.arm.data.qpos - b.arm.data.qpos), 0.08)
        self.assertTrue(
            np.allclose(
                np.subtract(b.arm.transforms()[0][:3], a.arm.transforms()[0][:3]),
                [55, 40, 18],
            )
        )
        pos = b.arm.data.xpos[b.arm.tool] * 1000 + b.arm.base
        self.assertAlmostEqual(np.linalg.norm(pos - b.arm.tip), 233, places=4)
        self.assertEqual(inspect_rig(self.lab, "005", rig)["status"], "ok")
        self.assertEqual(inspect_rig(self.lab, "005", Rig(base_y=-370))["status"], "ok")
        far = inspect_rig(self.lab, "005", Rig(base_y=-400))
        self.assertEqual(far["status"], "blocked")
        self.assertTrue(far["reason"])

    def test_tilt_changes_both_kinematics_and_shapes(self):
        rig = Rig(tilt_x=4, tilt_y=-2, offset_x=-0.3, shape="oval", diameter=3.4)
        w = RigWorld(self.lab, "005", rig)
        start = w.arm.tip.copy()
        for _ in range(12):
            w.step("drill", render=False)
        self.assertGreater(w.arm.tip[0] - start[0], 0.20)
        self.assertLess(w.arm.tip[1] - start[1], -0.08)
        self.assertLess(np.linalg.norm(np.cross(w.arm.tip - start, w.axis)), 0.1)
        tip, shaft = w.tool_mesh()
        extent = (tip[0] - w.arm.tip) @ w.axis
        self.assertAlmostEqual(extent.max(), 1.7 * 1.3, places=1)
        self.assertAlmostEqual(
            ((shaft[0] - w.arm.tip) @ w.axis).max(), rig.tcp - 178, places=1
        )
        self.assertEqual(w.record()["tool_radius"], 1.7)

    def test_physics_and_replay(self):
        e = self.engine
        a = e.open("005", "rig_access", 0, rig=Rig())
        b = e.open("005", "rig_access", 0, rig=Rig(diameter=2.6))
        self.assertGreater(
            score(e.trace(a, 0))["cut"], score(e.trace(b, 0))["cut"] + 15
        )
        self.assertEqual(a["format"], "drillbench.project/2")
        bad = json.loads(json.dumps(a))
        bad["rig"]["base_x"] = 10
        with self.assertRaises(ValueError):
            e.validate(bad)
        fork = e.fork(a, 0, 0, 45, "hold")
        self.assertEqual(e.trace(fork, 1)[-1]["cut"], 0)
        self.assertEqual(e.trace(fork, 1)[-1]["peak_probe_load"], 0)
        self.assertEqual(
            Runtime().trace(json.loads(json.dumps(fork)), 1), e.trace(fork, 1)
        )
        for i in (a, b, a):
            self.assertEqual(e.seek(i, 0, 40).record()["cut"], e.trace(i, 0)[40]["cut"])

    def test_feedback_uses_force_and_records_delay(self):
        e = self.engine
        p = e.open("005", "rig_guard", 1, rig=Rig(load_limit=0.30))
        rows = e.trace(p, 0)
        k = rows[-1]["alarm"]
        self.assertIsNotNone(k)
        self.assertGreaterEqual(rows[k]["peak_n"], 0.30)
        self.assertEqual(rows[k + 1]["request"], "lift")
        self.assertEqual(rows[k + 2]["command"], "lift")
        self.assertEqual(rows[-1]["peak_probe_load"], 0)
        self.assertEqual(e.seek(p, 0, 100).record()["alarm"], k)

    def test_duration(self):
        for case in ("005", "034", "056"):
            for policy in ("rig_access", "rig_goal", "rig_intact", "rig_partial"):
                w = RigWorld(self.lab, case, Rig())
                tape = motion_plan(w, policy)
                self.assertEqual(len(tape), 105)
                self.assertEqual(tape.count("mount_probe"), int(policy != "rig_goal"))

    def test_uncertain_plane_and_blind_stop(self):
        e = self.engine
        rig = Rig(bias=-0.8, uncertainty=0.8, load_limit=3)
        for lag in (0, 1):
            a = e.open("005", "rig_goal", lag, rig=rig)
            b = e.open("005", "rig_bound", lag, rig=rig)
            ta = e.trace(a, 0)
            tb = e.trace(b, 0)
            self.assertGreater(ta[-1]["spill"], 0.0)
            self.assertEqual(tb[-1]["spill"], 0.0)
            self.assertGreater(tb[-1]["coverage"], 80.0)
            self.assertAlmostEqual(tb[25]["planned_gap"] - tb[25]["clearance"], 0.8)
            self.assertEqual(e.seek(b, 0, 105).record()["cut"], tb[-1]["cut"])

    def test_flow_gain_is_separate_from_removal(self):
        e = self.engine
        a = e.trace(e.open("005", "rig_goal", 0), 0)[-1]
        b = e.trace(e.open("005", "rig_goal", 0, rig=Rig(flow=1.5)), 0)[-1]
        self.assertGreater(a["leak"], 0)
        self.assertAlmostEqual(b["cut"], a["cut"])
        self.assertAlmostEqual(b["leak"], a["leak"] * 1.5)
        self.assertAlmostEqual(b["issued"], b["active"] + b["drained"], places=7)
