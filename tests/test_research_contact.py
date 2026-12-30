"""Experimental stock loading is opt-in and does not rewrite the reference path."""

from tempfile import TemporaryDirectory
from pathlib import Path
import json
import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from drillbench.studio.contact import compare, save, penalty, validate_density
from drillbench.studio.core import Runtime
from drillbench.studio.rig import Rig, RigWorld
from scripts.research.robustness import handpiece


class PenaltyNumerics(unittest.TestCase):
    def test_parameter_domain(self):
        for k in [True, -0.001, 82, float("nan"), float("inf"), "1", None]:
            with self.assertRaises(ValueError):
                validate_density(k)
        for k in [0, 2.7, 27.0, 81.0]:
            self.assertEqual(validate_density(k), k)

    def test_side_and_both_caps(self):
        # At 27 N/mm^4 and 1/27 mm^3 per sample the penalty is 1 N/mm.
        axis = np.array([0.0, 0.0, 1.0])
        rig = Rig(diameter=3.0)
        a = penalty(np.array([[0.88, 0.0, 4.0]]), axis, rig, "drill", 27.0)
        self.assertEqual(a.count, 1)
        self.assertAlmostEqual(a.depth, 0.2)
        self.assertAlmostEqual(a.energy, 0.02)
        np.testing.assert_allclose(a.force, [-0.2, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(a.moment, [0.0, -0.0008, 0.0], atol=1e-12)
        b = penalty(
            np.array(
                [
                    [0.0, 0.4, 1.54],
                    [0.0, 0.0, 0.9],
                    [0.0, 0.4, rig.reach - 0.09],
                    [0.0, 0.0, rig.reach + 1],
                ]
            ),
            axis,
            rig,
            "drill",
            27.0,
        )
        self.assertEqual(b.count, 2)
        np.testing.assert_allclose(b.force, [0, 0, -0.05], atol=1e-12)
        np.testing.assert_allclose(b.moment, [-0.00002, 0, 0], atol=1e-12)

    def test_probe_no_double_count_and_differential_work(self):
        # The head covers the overlapping front of the cylinder.
        rig = Rig(probe=2.0)
        pts = np.array(
            [[0.3, 0.0, 0.2], [0.1, -0.5, 2.4], [-0.4, 0.2, 5.6], [2.1, 0.4, 1.5]]
        )
        axis = np.array([0.0, 0.0, 1.0])
        one = penalty(pts[:1], axis, rig, "probe", 27)
        self.assertEqual(one.count, 1)
        self.assertAlmostEqual(one.depth, 1.0 - np.linalg.norm(pts[0]))
        R = Rotation.from_rotvec([0.07, -0.04, 0.1]).as_matrix()
        pts, axis = pts @ R.T, R @ axis
        x = penalty(pts, axis, rig, "probe", 13)
        self.assertEqual(x.count, 3)
        h = 1.0e-6

        def energy(p, a):
            return penalty(p, a, rig, "probe", 13).energy

        for i, u in enumerate(np.eye(3)):
            # U in N mm, translation in mm and rotation in radians.
            f = (energy(pts + h * u, axis) - energy(pts - h * u, axis)) / (2 * h)
            m = (
                energy(pts, Rotation.from_rotvec(-h * u).apply(axis))
                - energy(pts, Rotation.from_rotvec(h * u).apply(axis))
            ) / (2 * h * 1000)
            self.assertAlmostEqual(f, x.force[i], places=8)
            self.assertAlmostEqual(m, x.moment[i], places=10)
        with self.assertRaises(ValueError):
            penalty(pts, axis, rig, "blade", 27)


class ReactionPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Runtime()
        cls.p = cls.e.open("111", "rig_access", 0, rig=handpiece("111", 3))
        cls.doc = dict(project=cls.p, tick=72, index=0, compare=0)

    def test_offset_force_matches_jacobian_virtual_work(self):
        w = RigWorld(self.e.lab, "005", Rig())
        arm = w.arm
        f = np.array([0.31, -0.48, 0.075])
        offset_mm = np.array([0.5, 0.6, 8.9])
        xyz = arm.data.site_xpos[arm.site] + offset_mm * 0.001
        jac = np.zeros((3, 6))
        mj.mj_jac(arm.m, arm.data, jac, None, xyz, arm.tool)
        arm.contact_moment_nm[:] = np.cross(offset_mm, f) * 0.001
        arm.step(w.target, f)
        np.testing.assert_allclose(
            arm.data.qfrc_applied, jac.T @ f, atol=1.0e-12, rtol=0
        )

    def test_controls_have_identical_digest_and_states(self):
        nominal = self.e.open("005", "rig_goal", 1, rig=Rig())
        for doc, k in [(dict(self.doc, project=nominal), 27), (self.doc, 0)]:
            res = compare(self.e, doc, k)
            report = res["report"]
            self.assertEqual(
                report["reference"]["digest"], report["alternative"]["digest"]
            )
            self.assertEqual(report["peak_tip_delta_mm"], 0.0)
            self.assertEqual(report["peak_contact_n"], 0.0)
            for key, value in res["reference"].items():
                np.testing.assert_array_equal(value, res["alternative"][key])

    def test_feedback_changes_motion_only_after_contact(self):
        old = self.p["paths"][0]["digest"]
        res = compare(self.e, self.doc, 27)
        report = res["report"]
        self.assertEqual(report["reference"]["digest"], old)
        self.assertNotEqual(report["alternative"]["digest"], old)
        self.assertEqual(report["reference"]["guard_samples"], 5)
        self.assertEqual(report["first_contact_sample"], 1151)
        self.assertGreater(report["peak_contact_n"], 0.0)
        self.assertGreater(report["peak_contact_moment_nm"], 0.0)
        self.assertGreater(report["peak_tip_delta_mm"], 0.0)
        self.assertEqual(self.p["paths"][0]["digest"], old)
        a, b = res["reference"], res["alternative"]
        np.testing.assert_array_equal(a["request"], b["request"])
        np.testing.assert_array_equal(a["tip_mm"][:1152], b["tip_mm"][:1152])
        self.assertGreater(
            np.linalg.norm(a["tip_mm"][1152] - b["tip_mm"][1152]), 1.0e-10
        )
        with TemporaryDirectory() as d:
            folder = Path(d) / "paired"
            save(res, folder)
            self.assertEqual(
                json.loads((folder / "contact.json").read_bytes())["alternative"],
                report["alternative"],
            )
            with np.load(folder / "paired.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw["a_tip_mm"], a["tip_mm"])
                np.testing.assert_array_equal(raw["b_tip_mm"], b["tip_mm"])
                self.assertEqual(raw["contact_n"].shape, (5251, 3))
            self.assertEqual(
                len((folder / "paired.csv").read_text().splitlines()), 5252
            )
            with self.assertRaises(FileExistsError):
                save(res, folder)
