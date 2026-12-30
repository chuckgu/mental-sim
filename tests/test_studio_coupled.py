"""Cross-version Studio contracts on real VerSe geometries and simulated motion."""

import unittest
import numpy as np

from drillbench.atlas.env import Lab
from drillbench.navigation import CASES
from drillbench.navigation.fixtures import bone
from drillbench.studio.coupled import Coupled, FittedPatch
from scripts.check_studio_fit import occupied


class CoupledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(bone)

    def test_static_fit(self):
        for case in CASES:
            with self.subTest(case=case):
                w = Coupled(self.lab, case, False)
                p = w.tissue.p
                self.assertIsInstance(p, FittedPatch)
                self.assertEqual(len(p.rest), 2327)
                self.assertEqual(len(set(p.tags)), 4)
                self.assertGreater(p.fixed.sum(), 0)
                self.assertFalse(occupied(w, w.tissue.rest).any())
                self.assertFalse(occupied(w, w.tissue.rest + w.tissue.u).any())
                self.assertEqual(len(w.stock.removed), 0)
                self.assertAlmostEqual(w.arm.tip[2], 39, places=3)
                self.assertTrue(np.isfinite(p.spring).all())
                self.assertTrue((p.spring[:, 0] > 0).all())

    def test_intact_blocks_probe(self):
        w = Coupled(self.lab, "005", False)
        w.step("mount_probe", render=False)
        for _ in range(38):
            w.step("lower", render=False)
        self.assertEqual(w.status, "bone")
        self.assertGreater(w.arm.tip[2], 35)
        self.assertEqual(w.record()["peak_probe_load"], 0)
        self.assertEqual(w.record()["cells"], 0)

    def test_same_program_real_cut_and_replay(self):
        from drillbench.studio.core import Runtime, score
        from drillbench.studio.coupled import ENGINE, TASK

        runner = Runtime()
        p = runner.open("005", "contact", 0)
        self.assertEqual((p["engine"], p["task"]), (ENGINE, TASK))
        rows = runner.trace(p, 0)
        self.assertTrue(score(rows)["probe_contact"])
        self.assertGreater(rows[-1]["peak_drill_load"], 0)
        self.assertGreater(max(r["ligament"] for r in rows), 0.1)
        self.assertTrue(
            any(r["tool"] == "probe" and r["ligament_load"] > 0 for r in rows)
        )
        start = (
            next(
                i
                for i, r in enumerate(rows)
                if r["ligament_load"] > 0 and r["tool"] == "probe"
            )
            - 2
        )
        q = runner.fork(p, 0, start, 4, "lift")
        self.assertEqual(runner.trace(q, 1)[: start + 1], rows[: start + 1])
        self.assertEqual(runner.trace(q, 1)[-1]["peak_probe_load"], 0)
        self.assertEqual(Runtime().trace(q, 1), runner.trace(q, 1))
        with self.assertRaises(ValueError):
            runner.validate({**p, "engine": "atlas-l4/1"})
        for name in ("intact", "partial"):
            control = runner.open("005", name, 0)
            trial = runner.trace(control, 0)
            self.assertEqual(trial[-1]["peak_probe_load"], 0)
            self.assertGreater(trial[-1]["blocked"], 0)
            self.assertEqual(trial[-1]["cut"] > 0, name == "partial")
            self.assertEqual(
                [r["request"] for r in trial[52:]], [r["request"] for r in rows[52:]]
            )
            self.assertLess(trial[-1]["cut"], rows[-1]["cut"])
        for k in (0, 30, 45, 57, 85, 105):
            state = runner.seek(p, 0, k)
            self.assertEqual(state.k, k)
            self.assertEqual(state.record()["ligament"], rows[k]["ligament"])
            self.assertFalse(occupied(state, state.tissue.rest + state.tissue.u).any())

    def test_motion_checks_include_shaft_and_fixed_bone(self):
        w = Coupled(self.lab, "005", False)
        target = np.array([-5.0, -8.0, 25.0])
        w.stock.field.fill(0)
        self.assertFalse(w.collision(target, "probe"))
        w.stock.field[39, 12, 60] = 1.0  # z=34, far from tip
        self.assertTrue(w.collision(target, "probe"))
        w.stock.field.fill(0)
        from unittest.mock import patch

        with patch.object(w.tissue.p, "fixed_bone", np.array([[-5.0, -8.0, 43.0]])):
            self.assertTrue(w.collision(target, "probe"))

    def test_audited_episode_and_resume(self):
        from drillbench.studio.contact_bench import Audited, node_counts

        w = Audited(self.lab, "004", False)
        for _ in range(5):
            w.step("drill", lag=1, render=False)
        snap = w.snapshot()
        expected = w.step("lift", lag=1, render=False)
        w.restore(snap)
        self.assertEqual(w.step("lift", lag=1, render=False), expected)
        self.assertEqual(node_counts(w), (0, 0))
        self.assertGreater(w.tissue.p.fixed.sum(), 0)
