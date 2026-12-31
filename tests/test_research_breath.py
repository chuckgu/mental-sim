"""Mechanical tests only. No liquid, camera, or hidden evaluation cases."""

import math
import unittest
import numpy as np


class SupportTests(unittest.TestCase):
    def test_excursion_is_peak_to_peak_and_initial_registration_does_not_know_phase(
        self,
    ):
        from drillbench.studio.breath import Breath

        for shift in (0.0, 0.125, 0.625):
            wave = Breath(1.1, shift)
            self.assertAlmostEqual(wave.displacement(0.0), 0.0)
            top = wave.displacement((1 / 3 - shift) * 5)
            base = wave.displacement(-5 * shift)
            self.assertAlmostEqual(top - base, 1.1)
            self.assertAlmostEqual(wave.displacement(-0.3), wave.displacement(4.7))
            for t in (0.0, 5.0 / 3, 10.0):
                x = t - shift * 5
                self.assertLess(
                    abs(wave.displacement(x + 1.0e-5) - wave.displacement(x - 1.0e-5)),
                    1.0e-8,
                )
        for args in ((-1.0,), (math.inf,), (0.0, -1.0), (1.0, 1.0), (1.0, 0.0, 0.0)):
            with self.assertRaises(ValueError):
                Breath(*args)

    def test_compression_and_recovery_respect_the_work_of_the_contact(self):
        from drillbench.studio.breath import Support

        for dt in (0.001, 0.002, 0.004):
            s = Support()
            work = spent = 0.0
            for j in range(round(3 / dt)):
                f = 3.0 if j < round(1.5 / dt) else 0.0
                before = s.x
                step = s.preview(dt)
                self.assertEqual(s.x, before)
                change = step.increment(f)
                s.accept(step, f)
                self.assertAlmostEqual(s.x, before + change)
                work -= f * change
                spent += s.c * change**2 / dt
                self.assertAlmostEqual(work, spent + s.energy_nmm(), places=11)
                if j == round(1.5 / dt) - 1:
                    self.assertAlmostEqual(s.x, -3.0 / s.k, places=9)
            self.assertLess(abs(s.x), 1.0e-9)

    def test_midpoint_converges_to_damped_step_response(self):
        from drillbench.studio.breath import Support

        diffs = []
        for dt in (0.002, 0.001, 0.0005):
            s = Support()
            z = s.c / (2 * math.sqrt(s.m * s.k))
            w = math.sqrt(s.k / s.m)
            u = w * math.sqrt(1 - z * z)
            errors = []
            for j in range(round(0.08 / dt)):
                s.accept(s.preview(dt), 1.0)
                t = (j + 1) * dt
                exact = (
                    math.exp(-z * w * t)
                    * (math.cos(u * t) + z * w * math.sin(u * t) / u)
                    - 1
                ) / s.k
                errors.append(abs(exact - s.x))
            diffs.append(max(errors))
        self.assertLess(diffs[-1], 0.002)
        self.assertLess(diffs[1], 0.3 * diffs[0])
        self.assertLess(diffs[2], 0.3 * diffs[1])

    def test_same_increment_in_lab_and_moving_coordinates_with_an_active_contact(self):
        from drillbench.studio.breath import Support, frame_force

        # Direct 4 by 4 solve for lab arm (3) and bone yielding (1). Off-axis inertia.
        mass = np.array([[4.0, 0.5, 0.4], [0.5, 3.0, 1.0], [0.4, 1.0, 4.0]]) * 0.001
        k, c = mass * 10000, mass * 200
        arm = np.array([0.12, -0.03, 0.0])
        z = np.array([0.0, 0.0, 1.0])
        contact = 1000.0
        bone = Support()
        dt = 0.002
        p = arm.copy()
        v = z * 0.0
        b = 0.0
        speed = 0.0
        for i in range(1, 71):
            delta = 0.003 * math.cos(i * 0.13)
            target = np.array([0.0, 0.0, -0.4])
            free = bone.preview(dt)
            keff = mass / dt**2 + c / dt + k
            a = np.zeros((4, 4))
            a[:3, :3] = keff + contact * np.outer(z, z)
            a[3, 3] = 1 / free.compliance + contact
            a[3, :3] = a[:3, 3] = -contact * z
            rhs = k @ (target - p) + mass @ v / dt
            inc = contact * (b + delta - p[2])
            lab = np.linalg.solve(
                a, np.r_[rhs + inc * z, free.free_mm / free.compliance - inc]
            )
            fn = inc + contact * (lab[3] - lab[2])
            self.assertGreater(fn, 0)
            db = delta + free.increment(fn)
            self.assertAlmostEqual(db, delta + lab[3])
            rel = p - b * z
            feed = frame_force(mass, c, speed, db, dt)
            moving = np.linalg.solve(
                keff,
                k @ (target - (b + db) * z - rel)
                + mass @ (v - speed * z) / dt
                + feed
                + z * fn,
            )
            np.testing.assert_allclose(moving + db * z, lab[:3], atol=3.0e-15, rtol=0)
            bone.accept(free, fn)
            b += db
            speed = db / dt
            p += lab[:3]
            v = lab[:3] / dt


class RobotTests(unittest.TestCase):
    def test_moving_stock_is_invisible_to_the_lab_robot_in_free_space(self):
        from drillbench.studio.sweep import Sweep, Action
        from drillbench.studio.breath import Breath, Coupled, Support
        from drillbench.studio.lamina import TOP, RADIUS

        start = TOP + np.array([0.0, 0.0, RADIUS + 2.0])
        ref = Sweep(start=start)
        moving = Sweep(start=start)
        system = Coupled(moving, Breath(1.5, 0.18), Support())
        for j in range(120):
            a = Action((0.0, 0.75, -1.0), 0.0)
            expected = ref.step(a).sample
            (row,) = system.intervals(a)
            np.testing.assert_allclose(
                row.lab_tip, expected.tip_mm, rtol=0, atol=1.0e-8
            )
            self.assertEqual(row.tick.sample.load_n, 0.0)
            self.assertAlmostEqual(row.lab_tip[2], moving.drive.tip[2] + system.b)
        self.assertGreater(abs(system.b), 0.1)
        self.assertEqual(system.support.x, 0.0)

    def test_same_step_reaction_yields_without_unphysical_penetration(self):
        from drillbench.studio.sweep import Sweep, Action
        from drillbench.studio.breath import Breath, Coupled, Support
        from drillbench.studio.lamina import TOP, RADIUS

        w = Sweep(start=TOP + np.array([0.0, 0.0, RADIUS + 0.05]))
        sim = Coupled(w, Breath(), Support())
        disp = 0.0
        for j in range(100):
            (tick,) = sim.intervals(Action((0.0, 0.0, -1.0 if j < 65 else 0.0), 0.0))
            self.assertLess(abs(tick.spring_residual_nmm), 1.0e-10)
            self.assertLess(tick.tick.sample.overlap_mm, 0.01)
            self.assertLess(tick.tick.sample.balance_n, 1.0e-6)
            self.assertAlmostEqual(tick.bone_mm, sim.support.x)
            self.assertAlmostEqual(w.drive.target[2] + sim.b, sim.lab_target[2])
            disp = min(disp, tick.bone_mm)
        self.assertLess(disp, -0.02)
        self.assertEqual(w.grid.layer_mm3.sum(), 0.0)
        self.assertGreater(tick.tick.sample.force_n[2], 0.0)

    def test_real_arm_in_lab_with_replayed_forces_and_work(self):
        from scripts.research.breath_checks import lab

        rows = [lab(dt) for dt in (0.002, 0.001)]
        for r in rows:
            self.assertLess(r["lab_error_mm"], 1.0e-8)
            self.assertLess(r["support_max_residual_nmm"], 1.0e-12)
            self.assertLess(
                r["coupled_l1_residual_nmm"] / r["sum_absolute_work_nmm"], 0.0001
            )
            self.assertLess(r["min_x_mm"], -0.1)
            self.assertGreater(r["peak_n"], 1.0)
        self.assertLess(abs(rows[0]["peak_n"] / rows[1]["peak_n"] - 1), 0.01)

    def test_a_retry_consumes_only_the_two_half_intervals(self):
        from drillbench.studio.breath import Breath, Coupled, Support
        from drillbench.studio.sweep import Sweep, Action
        from drillbench.studio.servo import BalanceFailure
        from unittest.mock import patch

        a, b = [Coupled(Sweep(), Breath(1.1, 0.1), Support()) for _ in range(2)]
        action = Action((0.0, 0.0, -1.0), 0.0)
        solve = a.world.drive._solve

        def retry(dt, *args):
            if dt > 0.001:
                raise BalanceFailure("simulate a failed solve")
            return solve(dt, *args)

        with patch.object(a.world.drive, "_solve", retry):
            rows = list(a.intervals(action))
        for _ in range(2):
            b.step(action, 0.001)
        self.assertEqual(len(rows), 2)
        self.assertEqual(a.b, b.b)
        self.assertEqual(a.retries, 1)
        np.testing.assert_array_equal(a.world.drive.tip, b.world.drive.tip)
        np.testing.assert_array_equal(a.lab_target, b.lab_target)


class MarkerTests(unittest.TestCase):
    def test_causal_delayed_samples_and_constant_velocity_extrapolation(self):
        from drillbench.studio.breath import Marker, Breath

        # Three 30 Hz frame intervals span 100 ms. Last frame seen at .4s with .1s delay is .3s.
        for predict in (False, True):
            t = Marker(Breath(), 0.1, predict)
            for i in range(1, 201):
                t.record(i * 0.002, i * 0.004)
            self.assertAlmostEqual(t.read(0.4), 0.8 if predict else 0.6)
            self.assertAlmostEqual(t.read(0.398), 0.796 if predict else 2 * 8 / 30)
            self.assertAlmostEqual(t.read(0.3), 0.6 if predict else 0.4)
            # A later, arbitrarily large movement must not change any earlier answer.
            t.record(0.402, 200.0)
            self.assertAlmostEqual(t.read(0.4), 0.8 if predict else 0.6)
            with self.assertRaises(ValueError):
                t.read(0.61)
        with self.assertRaises(ValueError):
            Marker(Breath(), -0.1, False)

    def test_stationary_and_untracked_report_a_fixed_reference(self):
        from drillbench.studio.breath import Marker, Breath

        a = Marker(Breath(1.1, 0.1), None, False)
        for tm in (0.0, 0.002, 0.004):
            self.assertEqual(a.read(tm), 0.0)
        for delay in (0.0, 0.1, 0.2, 0.3):
            b = Marker(Breath(1.1, 0.1), delay, False)
            self.assertEqual(b.read(0.0), 0.0)

    def test_unseen_frame_is_missing_even_after_a_later_visible_sample(self):
        from drillbench.studio.breath import Breath, Marker

        for predict in (False, True):
            t = Marker(Breath(), 0.1, predict)
            for j in range(1, 7):
                t.record(j / 30, 42.0 if j == 1 else 0.0, visible=j != 1)
            self.assertEqual(t.read(0.1), 0.0)
            self.assertIsNone(t.read(0.14))
            self.assertEqual(t.read(0.2), 0.0)
