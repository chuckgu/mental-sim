"""Operational inertia and motor drag, measured against the actual virtual arm."""

import unittest

import numpy as np

from drillbench.spine.arm import Arm, build_model
from drillbench.studio.servo import Drive, Support
from drillbench.studio.actuation import inertia_kg, HOME, Robot
from drillbench.studio.milling import Mill
from scripts.research.drive import coupon
from scripts.research.motor import conditions, check_group


class Actuation(unittest.TestCase):
    def test_crank_matrix_from_joint_mass_matches_full_arm(self):
        m = build_model()
        inertia = inertia_kg(Arm(m, HOME))
        self.assertTrue(np.all(np.linalg.eigvalsh(inertia) > 0))
        np.testing.assert_allclose(inertia, inertia.T, atol=1.0e-11)
        self.assertGreater((10 * inertia)[2, 2], 56.0)
        self.assertLess((10 * inertia)[2, 2], 58.0)
        for force in 10.0 * np.eye(3):
            reference = Arm(m, HOME)
            for _ in range(150):
                reference.step(HOME, force)
            predicted = np.linalg.solve(inertia * 10.0, force)
            np.testing.assert_allclose(predicted, reference.tip - HOME, atol=0.002)
        self.assertAlmostEqual(np.linalg.inv(inertia)[1, 2], 0.32, places=2)

    def test_impulse_has_transverse_component_on_grid(self):
        start = [0, 0, 3]
        drive = Drive(coupon(1 / 3, Mill()), start)
        for _ in range(120):
            last = drive.step(start, 0.002, external_n=[0, 0, -10])
        self.assertAlmostEqual(last.tip_mm[1], -0.32, places=2)
        self.assertAlmostEqual(last.tip_mm[2] - 3.0, -0.29, places=2)

    def test_actual_arm_receives_force_and_produces_pose(self):
        g = coupon(1 / 3, Mill(rpm=0))
        p = np.array([0.0, 0.0, 1.65])
        robot = Robot(p)
        drive = Drive(g, p, robot=robot)
        matrices = []
        for tick in range(60):
            s = drive.step(p - [0, 0, (tick + 1) * 0.008], 0.002)
            np.testing.assert_allclose(s.tip_mm, robot.position, atol=1.0e-8)
            np.testing.assert_allclose(robot.applied_n, s.force_n, atol=1.0e-10)
            self.assertLess(s.balance_n, 1.0e-5)
            matrices.append(robot.inertia.copy())
        self.assertGreater(np.max(abs(matrices[0] - matrices[-1])), 1.0e-6)
        self.assertGreater(abs(s.tip_mm[1]), 0.1)
        self.assertLess(s.overlap_mm, 0.1)
        self.assertGreater(s.load_n, 1.0)

    def test_persisting_uncut_load_drags_rotor(self):
        grid = coupon(1 / 3, Mill(rpm=20000, max_power_w=60))
        drive = Drive(grid, [0, 0, 1.65])
        count = 0
        for i in range(250):
            s = drive.step([0, 0, 1.65 - 0.014 * (i + 1)], 0.002)
            if s.drag_nm > 0:
                self.assertGreater(s.overlap_mm, 0.0)
                self.assertLess(s.next_rpm, s.cut.rpm)
                self.assertLessEqual(
                    s.cut.torque_nm, grid.mill.torque_limit(s.cut.rpm) + 1.0e-10
                )
                self.assertGreater(s.drag_heat_j, 0.0)
                count += 1
            if s.stalled:
                break
        self.assertGreater(count, 1)

    def test_stall_convergence_at_four_step_sizes(self):
        self.assertEqual(len(list(conditions(0.30))), 6)
        for args in conditions(0.30):
            with self.subTest(args=args):
                report = check_group(args)
                self.assertTrue(report["equal_stall"])
                self.assertLessEqual(report["rpm_spread"], 0.05)
                self.assertLessEqual(report["max_overlap_mm"], 0.10)

    def test_non_physical_friction_input(self):
        for x in (-0.1, 1.0e5, float("nan")):
            with self.assertRaises(ValueError):
                Support(mu=x)
