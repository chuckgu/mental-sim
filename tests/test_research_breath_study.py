"""CPU study interface and matched policy observations."""

import unittest

import numpy as np


class StudyTests(unittest.TestCase):
    def test_rigid_observations_and_bone_removal_match_the_original_bare(self):
        from scripts.research.laminotomy_limits import Bare
        from scripts.research.breath_study import Job, ArmRun, practice_cases
        from drillbench.studio.live import Motion
        from drillbench.studio.laminotomy import PLAN

        job = Job("p05.2")
        old = Bare(practice_cases()[job.case])
        new = ArmRun(job)
        p = (*PLAN.line_mm[0], 1.65)
        np.testing.assert_array_equal(old.observe().arm, new.observe().arm)
        for _ in range(6):
            m = Motion(p, 5.0, PLAN.rpm)
            a = old.step(m)
            b = new.step(m)
            np.testing.assert_allclose(a.arm, b.arm, atol=1.0e-8, rtol=0.0)
        self.assertGreater(old.machine.world.grid.layer_mm3.sum(), 0.0)
        np.testing.assert_allclose(
            old.machine.world.grid.wear, new.machine.world.grid.wear, atol=1.0e-8
        )

    def test_post_decision_branches_start_from_identical_accepted_state(self):
        from scripts.research.breath_study import ArmRun, Job, tails
        from drillbench.studio.live import Motion

        run = ArmRun(Job("p01.2", 1.1, 2, 5.0))
        run.step(Motion())
        w = run.machine.world
        before = (w.grid.elapsed, run.system.b, w.drive.rpm)
        q = w.drive.robot.arm.data.qpos.copy()
        first = tails(run.system, run._case.thickness_mm, seconds=0.5)
        self.assertEqual((w.grid.elapsed, run.system.b, w.drive.rpm), before)
        np.testing.assert_array_equal(q, w.drive.robot.arm.data.qpos)
        self.assertEqual(first, tails(run.system, run._case.thickness_mm, seconds=0.5))
        self.assertGreater(first["lift"]["raised_mm"], 1.9)
        self.assertLess(abs(first["hold"]["raised_mm"]), 0.01)

    def test_only_the_registered_practice_cases_are_used(self):
        from scripts.research.breath_study import design, practice_cases

        jobs = list(design("primary"))
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), 4 * 25 * 3)
        self.assertEqual({j.phase for j in jobs if j.size}, set(range(8)))
        self.assertEqual({j.size for j in jobs}, {0.0, 0.65, 1.1, 1.5})
        self.assertEqual({j.k for j in jobs}, {None, 9.27, 5.0})
        self.assertTrue({j.case for j in jobs} <= practice_cases().keys())

    def test_encoder_samples_use_marker_available_at_that_time(self):
        from scripts.research.breath_study import ArmRun, Job
        from scripts.research.laminotomy_limits import Bare
        from drillbench.studio.live import Motion

        run = ArmRun(Job("p01.2", 1.5, 1, 5.0, 0.1))
        run.step(Motion())
        adjusted = run.step(Motion())
        lab = Bare.observe(run)
        timestamps = 0.2 - np.arange(49, -1, -1) * 0.002
        shifts = [run.marker.read(t) for t in timestamps]
        self.assertGreater(max(shifts) - min(shifts), 0.01)
        np.testing.assert_allclose(
            lab.arm[:, 2] - adjusted.arm[:, 2], shifts, atol=1e-12
        )
        np.testing.assert_array_equal(lab.arm[:, 3:], adjusted.arm[:, 3:])
        self.assertEqual(adjusted.tip_mm, tuple(adjusted.arm[-1, :3]))

    def test_freeze_replays_from_a_late_checkpoint(self):
        from scripts.research.breath_study import ArmRun, Job, no_recoil
        from drillbench.studio.live import Motion
        from drillbench.studio.laminotomy import PLAN

        run = ArmRun(Job("p03.2", k=9.27))
        m = Motion((*PLAN.line_mm[0], 1.45), 4.0)
        run.step(m)
        run.step(m)
        self.assertAlmostEqual(sum(dt for _, dt, _ in run.replay), 0.1)
        # Synthetic switch in free space. The clock must start at 100 ms.
        run.at_open = 0.16
        run.tail = [
            (0.1 + 0.002 * i, d, 0.0, 0.0)
            for i, (_, _, d) in enumerate(run.replay, 1)
            if i >= 30
        ]
        comparison = no_recoil(run)
        self.assertAlmostEqual(comparison["max_added_mm"], 0.0, places=10)
        self.assertAlmostEqual(run.system.world.grid.elapsed, 0.2)
        self.assertIsNone(run.system.support)

    def test_matched_withdrawals_use_observed_surface_and_restore_the_arm(self):
        from scripts.research.breath_study import ArmRun, Job, withdrawals
        from drillbench.studio.live import Motion
        from drillbench.studio.laminotomy import PLAN

        run = ArmRun(Job("p05.2", 1.1, 2, 9.27))
        cmd = Motion((*PLAN.line_mm[0], 2.3), 4.0, PLAN.rpm)
        for _ in range(3):
            o = run.step(cmd)
        before = run.system.lab_target.copy()
        start = run.system.world.grid.elapsed
        arch = withdrawals(run, 0.2, o.tip_mm[2], seconds=0.6)
        self.assertEqual(
            set(arch), {"near_still", "near_turn", "out_still", "out_turn"}
        )
        np.testing.assert_array_equal(run.system.lab_target, before)
        self.assertEqual(run.system.world.grid.elapsed, start)
        self.assertAlmostEqual(arch["near_turn"]["goal_mm"], 2.0)
        self.assertEqual(arch["near_still"]["on_s"], 0.0)
        self.assertGreater(arch["near_turn"]["on_s"], 0.1)
        self.assertGreater(arch["near_turn"]["raised_mm"], 1.9)
        for label in ("out_still", "out_turn"):
            self.assertAlmostEqual(
                arch[label]["goal_mm"], 0.2 + PLAN.radius_mm + 1.2 - o.tip_mm[2]
            )
            self.assertIsNotNone(arch[label]["exit_s"])
            self.assertIsNotNone(arch[label]["arrival_s"])
            self.assertGreater(arch[label]["end_clearance_mm"], 0.0)

    def test_path_speed_and_marker_speed_are_separate_even_at_the_speed_cap(self):
        from scripts.research.breath_study import follow

        target = np.array((1.0, 2.0, 4.0))
        goal = np.array((4.0, 2.0, 3.0))
        for speed in (2.0, 6.5):
            cmd, transport = follow(target, goal, speed, 0.002, 60000.0, 1.0, 1.09)
            gain = min(1.0, 7.0 / np.hypot(speed, 5.0))
            np.testing.assert_allclose(cmd.velocity_mm_s, [speed * gain, 0.0, 5 * gain])
            self.assertAlmostEqual(transport, 5 * gain)
        self.assertIsNotNone(follow(target, None, 0.0, 0.002, 0.0, 1.0, 0.91))
        self.assertEqual(follow(target, None, 0.0, 0.002, 0.0, 1.0, 0.91)[1], -5.0)
        np.testing.assert_array_equal(target, [1.0, 2.0, 4.0])

    def test_groove_height_follows_a_1p5_mm_breath_during_a_lateral_cut(self):
        from scripts.research.breath_study import ArmRun, Job
        from drillbench.studio.live import Motion
        from drillbench.studio.lamina import TOP
        from drillbench.studio.laminotomy import PLAN

        run = ArmRun(Job("p05.2", 1.5, 0, None, 0.0, False))
        a, b = PLAN.line_mm
        z = PLAN.radius_mm + run._case.rise_mm - 0.30
        for _ in range(6):
            run.step(Motion((*a, z), 5.0, PLAN.rpm))
        lateral = Motion((*b, z), 2.0, PLAN.rpm)
        goal = np.array(run.aim(lateral).target_mm) + TOP
        w = run.machine.world
        before = w.grid.total_mm3
        measurements = []
        original = run._referee

        def measure(row):
            original(row)
            actual = w.drive.target
            if np.linalg.norm((goal - actual)[:2]) > 0.3:
                measurements.append((actual[2] - goal[2], run.system.b))

        run._referee = measure
        for _ in range(15):
            run.step(lateral)
        errors, motion = np.asarray(measurements).T
        self.assertGreater(len(errors), 600)
        self.assertGreater(np.ptp(motion), 0.4)
        self.assertGreater(w.grid.total_mm3, before)
        self.assertLessEqual(max(abs(errors)), 0.05)

    def test_tracking_integrates_only_the_governed_translation(self):
        from scripts.research.breath_study import ArmRun, Job
        from drillbench.studio.live import Motion

        run = ArmRun(Job("p05.2", 1.5, 1, None, 0.0, False))
        start = run.system.lab_target.copy()
        run.machine.world._govern = lambda v: 0.25
        run.step(Motion())
        self.assertGreater(run.taken, 0.01)
        self.assertLess(run.taken, run.marker.read(0.1))
        np.testing.assert_allclose(
            run.system.lab_target - start, [0.0, 0.0, run.taken], atol=1e-12
        )

    def test_refining_the_return_changes_only_the_clock_after_the_decision(self):
        from scripts.research.breath_study import (
            ArmRun,
            Job,
            withdrawal_steps,
            withdrawals,
        )
        from drillbench.studio.live import Motion

        for case, has_extra in [("p01.2", False), ("p05.2", True)]:
            run = ArmRun(Job(case, 1.1, 3, 5.0))
            for _ in range(3):
                o = run.step(Motion((0.0, 0.0, 2.3), 4.0, 0.0))
            w = run.system.world
            state = (w.grid.elapsed, w.dt, run.system.speed, run.system.retries)
            support = (run.system.support.x, run.system.support.v)
            target = run.system.lab_target.copy()
            tip = run.system.robot.robot.position.copy()
            main = withdrawals(run, 0.2, o.tip_mm[2], seconds=0.006)
            levels = withdrawal_steps(run, 0.2, o.tip_mm[2], seconds=0.006)
            self.assertEqual(
                set(levels), {"2000", "1000", "500"} | ({"250"} if has_extra else set())
            )
            self.assertEqual(set(levels["2000"]), {"out_still"})
            ref = levels["2000"]["out_still"]
            self.assertEqual(main["out_still"], {k: ref[k] for k in main["out_still"]})
            for us, branches in levels.items():
                if us in ("500", "1000"):
                    self.assertEqual(set(branches), set(main))
                for mode, item in branches.items():
                    self.assertEqual(item["goal_mm"], main[mode]["goal_mm"])
                    self.assertEqual(item["accepted_steps"], 6000 // int(us))
                    self.assertAlmostEqual(item["duration_s"], 0.006)
                    self.assertEqual(item["work_nmm"], 0.0)
                    self.assertEqual(item["overlap_mm"], 0.0)
            self.assertEqual(
                state, (w.grid.elapsed, w.dt, run.system.speed, run.system.retries)
            )
            self.assertEqual(support, (run.system.support.x, run.system.support.v))
            np.testing.assert_array_equal(run.system.lab_target, target)
            np.testing.assert_array_equal(run.system.robot.robot.position, tip)
