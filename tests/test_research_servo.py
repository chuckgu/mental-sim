"""Safety-relevant contact checks, independent of M0 and prescribed wear."""

from dataclasses import replace
import math
import unittest
import numpy as np

from drillbench.studio.cut import ENGINE, Layer
from drillbench.studio.milling import CuttingGrid, Mill
from drillbench.studio.servo import Drive, Patch, Support, affordable, overlap_mm
from scripts.research.drive import press, breakthrough, sweep


class Implicit(unittest.TestCase):
    def test_stopped_cortex_at_four_mm_per_s(self):
        data = press(rpm=0, feed=4, depth=4)
        self.assertEqual(data["engine"], ENGINE)
        self.assertEqual(data["volume_mm3"], 0.0)
        self.assertEqual(data["compacted_mm3"], 0.0)
        self.assertEqual(data["work_j"], 0.0)
        self.assertLessEqual(data["deepest_mm"], 0.15)
        self.assertGreater(data["alarm_s"], 0.9)
        self.assertGreater(data["lag_mm"], 3.85)
        self.assertGreater(data["peak_force_n"], 80.0)
        self.assertLess(abs(data["spring_n"] - data["final_axial_n"]), 0.2)
        self.assertLess(data["balance_n"], 1e-5)

    def test_commanded_1p6_mm_does_not_imply_motor_saturation(self):
        for law in ("size:bite", "size-slip:speed"):
            data = press(law=law, feed=7, rpm=20000, depth=1.6, audit=True)
            self.assertLessEqual(data["largest_blocked_mm"], 0.10)
            self.assertGreater(data["lag_mm"], 0.15)
            self.assertGreater(data["peak_force_n"], 5.0)
            self.assertLess(data["balance_n"], 1e-5)
            self.assertLess(data["work_error_j"], 1e-10)
            self.assertLess(data["volume_error_mm3"], 1e-10)
            self.assertLess(data["servo_error_j"], 1e-10)
            self.assertLess(data["geom_error_mm3"], 1e-10)
            if law == "size:bite":
                self.assertGreater(data["limited_s"], 0.0)
                self.assertLess(data["lowest_rpm"], 20000)
            else:
                self.assertEqual(data["limited_s"], 0.0)
                self.assertEqual(data["lowest_rpm"], 20000.0)

    def test_saturation_cannot_tunnel(self):
        # Continue the same press until both instruments actually stall.
        for law in ("size:bite", "size-slip:speed"):
            data = press(law=law, feed=7, rpm=20000, depth=4.0, audit=True)
            self.assertGreater(data["stalled_s"], 0.0)
            self.assertEqual(data["lowest_rpm"], 0.0)
            self.assertGreater(data["limited_s"], 0.0)
            self.assertLessEqual(data["largest_blocked_mm"], 0.10)
            self.assertGreater(data["lag_mm"], 0.15)
            self.assertGreater(data["peak_force_n"], 5.0)
            self.assertLess(data["lowest_rpm"], 20000)
            self.assertLess(data["balance_n"], 1e-5)
            self.assertLess(data["work_error_j"], 1e-10)
            self.assertLess(data["volume_error_mm3"], 1e-10)

    def test_last_crumbs_share_what_the_motor_can_give(self):
        """A little too much for the motor, though no cell needs the whole reach."""
        a = np.arange(-6, 7) / 3
        x = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1)
        mask = np.linalg.norm(x, axis=-1) < 0.7
        g = CuttingGrid((a, a, a), mask.astype("f"), np.full(mask.shape, Layer.CORTEX))
        g.wear[mask] = 0.9
        tip, axis = np.array([0.1, 0, 0]), np.array([0, 0, 1.0])
        patch = Patch(g, tip, axis, Support(), 0.002, 20000, 0.1)
        dx = np.array([0, 0, -0.01])
        whole = patch.resolve(dx, full=True)
        self.assertLess(whole.usage, 1.0)
        np.testing.assert_allclose(whole.take, 0.1)
        for part in (0.999, 0.9, 0.8):
            patch.limit = part * whole.torque
            less = patch.resolve(dx, full=True)
            self.assertAlmostEqual(less.torque / patch.limit, 1.0, 12)
            self.assertGreater(less.take.min(), 0.0)
            self.assertLessEqual(less.take.max(), 0.1)

    def test_affordable_part_of_the_reach(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            done, torque = rng.uniform(0.01, 0.9, 7), rng.uniform(0, 1, 7)
            torque[0] = 0.0
            limit = rng.uniform(0.01, 1.0) * torque.sum()
            part = affordable(done, torque, limit)
            need = torque * np.minimum(1.0, part / done)
            self.assertAlmostEqual(need.sum(), limit, 12)

    def test_sweep_has_no_phantom_penalty(self):
        result = sweep()
        self.assertGreater(result["volume_mm3"], 1.0)
        self.assertGreater(result["active_steps"], 50)
        self.assertEqual(result["limited_s"], 0.0)
        self.assertLess(result["max_force_difference"], 0.05)
        self.assertLess(result["constant_cap_difference"], 0.05)
        self.assertLess(result["largest_blocked_mm"], 1.0e-8)
        self.assertLess(result["balance_n"], 1e-5)

    def test_breakthrough_and_spring_release_converge(self):
        reference = breakthrough()
        self.assertGreater(reference["jump_mm"], 0.0)
        self.assertGreater(reference["through_s"], 0.1)
        self.assertGreater(reference["jump_time_s"], reference["through_s"])
        for change in [dict(h=1 / 6), dict(dt=0.001)]:
            sample = breakthrough(**change)
            self.assertLessEqual(abs(reference["jump_mm"] - sample["jump_mm"]), 0.05)
            self.assertLessEqual(
                abs(reference["through_s"] - sample["through_s"]), 0.05
            )
            self.assertLess(sample["work_error_j"], 1e-10)

    def test_trabecular_crushing_has_no_particles(self):
        data = press(rpm=0, feed=4, depth=0.45, material=Layer.TRABECULAR)
        stiff = press(rpm=0, feed=4, depth=0.45, material=Layer.CORTEX)
        self.assertEqual(data["volume_mm3"], 0.0)
        self.assertEqual(data["mineral_mm3"], 0.0)
        self.assertGreater(data["compacted_mm3"], 0.02)
        self.assertAlmostEqual(data["pore_release_mm3"], data["compacted_mm3"])
        self.assertGreater(data["deepest_mm"], stiff["deepest_mm"] + 0.05)
        self.assertGreater(data["crush_work_j"], 0.0)
        self.assertAlmostEqual(
            data["crush_work_j"], data["compacted_mm3"] * 1.92e-3, places=11
        )

    def test_collapse_then_remove_keeps_every_phase(self):
        h = 1 / 3
        centers = np.arange(-6, 7) * h
        z = centers + h * 0.5
        mask = np.broadcast_to(z < 0, (13,) * 3)
        g = CuttingGrid(
            (centers, centers, z),
            mask.astype("f"),
            np.full(mask.shape, Layer.TRABECULAR),
            Mill(rpm=0, plate=False),
        )
        drive = Drive(g, [0, 0, 1.65])
        for i in range(60):
            last = drive.step([0, 0, 1.65 - (i + 1) * 0.007], 0.002)
        original = g.fractions[0]
        self.assertTrue(g.compacted.any())
        self.assertEqual(g.total_mm3, 0.0)
        self.assertEqual(last.cut.mineral_mm3, 0.0)
        for i in range(140):
            last = drive.step([0, 0, 1.23 - 0.001 * i], 0.002, rpm=60000)
        self.assertGreater(g.mineral_mm3, 0.0)
        remaining = np.maximum(0, 1 - g.wear)
        mineral_left = remaining * original / (1 - g.compacted)
        self.assertLess(np.max(mineral_left - remaining), 1e-12)
        self.assertAlmostEqual(
            g.mineral_mm3, (original - mineral_left).sum() * h**3, places=10
        )
        self.assertAlmostEqual(
            g.wear.sum() * h**3, g.total_mm3 + drive.compacted_mm3, places=10
        )

    def test_invalid_command_does_not_mutate(self):
        a = np.arange(6) / 3
        mask = np.zeros((6,) * 3)
        g = CuttingGrid((a, a, a), mask, mask.astype(int))
        for kw in [
            dict(yield_mpa=0),
            dict(lambda_kg=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1))),
            dict(alarm_n=math.nan),
            dict(hard_n_mm=0),
        ]:
            with self.assertRaises(ValueError):
                Support(**kw)
        with self.assertRaises(ValueError):
            Drive(g, [math.nan, 0, 0])
        arm = Drive(g, [0, 0, 3])
        for cmd, dt, rpm in [
            ([1, 2, math.inf], 0.002, 0),
            ([1, 2, 3], 0, 0),
            ([0, 0, 3], 0.002, 90000),
        ]:
            with self.assertRaises(ValueError):
                arm.step(cmd, dt, rpm=rpm)
        self.assertEqual(g.index, 0)
        self.assertEqual(overlap_mm(g, arm.tip, arm.axis), 0)
        np.testing.assert_array_equal(arm.tip, [0, 0, 3])

    def test_five_n_release_without_material(self):
        a = np.arange(4) / 3
        mask = np.zeros((4,) * 3)
        for i, k in [(0, 10.0), (2, 23.0)]:
            d = Drive(
                CuttingGrid((a, a, a), mask, mask.astype(int)),
                [0, 0, 3],
                support=replace(
                    Support(), lambda_kg=((1, 0, 0), (0, 1, 0), (0, 0, 2.3))
                ),
            )
            start = d.tip.copy()
            force = np.eye(3)[i] * 5
            for _ in range(100):
                d.step(start, 0.002, external_n=force)
            loaded = d.tip.copy()
            self.assertAlmostEqual(loaded[i] - start[i], 5 / k, places=5)
            for _ in range(100):
                d.step(start, 0.002)
            self.assertAlmostEqual(loaded[i] - d.tip[i], 5 / k, places=5)
