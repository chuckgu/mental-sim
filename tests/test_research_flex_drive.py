"""A compliant window feeds back into the actual implicit arm step."""

from unittest import TestCase
from unittest.mock import patch
import numpy as np


def bench(start, name="dura", *, live=True):
    from drillbench.studio.actuation import Robot
    from drillbench.studio.flex_drive import CompliantDrive
    from drillbench.studio.flexion import Body
    from drillbench.studio.lamina import Experiment, specimen

    g = specimen(Experiment(), 1 / 3)
    # Isolate non-bony contact in this test only.
    g.solid[:] = False
    return CompliantDrive(
        g, start, body=Body(name, 6.0), robot=Robot(start) if live else None
    )


class Coupled(TestCase):
    def test_far_window_leaves_a_turning_mill_unchanged(self):
        from drillbench.studio.live import Machine, Motion
        from drillbench.studio.flex_drive import attach
        from drillbench.studio.flex_window import Window

        a, b = Machine(), Machine()
        drive = attach(b.world, Window(6.0, "dura").body)
        move = Motion((0.0, -1.5, 1.1), 1.0, 80000.0)
        before = a.run(100000, move(a.world))
        after = b.run(100000, move(b.world))
        self.assertEqual(before.samples.tobytes(), after.samples.tobytes())
        self.assertEqual(before.parcels.tobytes(), after.parcels.tobytes())
        self.assertGreater(before.samples["removed_mm3"].sum(), 0)
        self.assertEqual(drive.body.peak_mm, 0.0)
        self.assertFalse(drive.responses)
        with self.assertRaises(ValueError):
            attach(b.world, Window(6.0, "dura").body)

    def test_tissue_load_is_sent_to_mujoco_and_work_is_signed(self):
        from drillbench.studio.lamina import TOP, RADIUS

        start = TOP + np.array([0.05, 0.2, RADIUS - 6.0 + 0.003])
        d = bench(start)
        command = start - np.array([0.0, 0.0, 0.13])
        for _ in range(16):
            s = d.step(command, 0.002, rpm=0.0)
        self.assertTrue(d.responses)
        h = d.responses[-1]
        self.assertGreater(h.burr_n[2], 1e-5)
        np.testing.assert_allclose(s.force_n, h.burr_n, atol=1e-11)
        np.testing.assert_allclose(s.force_n, d.robot.applied_n, atol=1e-11)
        self.assertLess(np.linalg.norm(s.tip_mm - TOP - d.body.tools[0].point), 1e-8)
        np.testing.assert_allclose(s.tip_mm, d.robot.position)
        self.assertLess(h.balance_n, 1e-6)
        self.assertGreater(d.body.peak_mm, 0.02)
        self.assertGreater(sum(r.external_n_mm for r in d.responses), 0.0)
        self.assertEqual(d.grid.total_mm3, 0.0)

    def test_a_rejected_trial_cannot_advance_tissue_or_cut(self):
        from drillbench.studio.lamina import TOP, RADIUS
        from drillbench.studio.servo import BalanceFailure

        start = TOP + np.array([0.0, 0.0, RADIUS - 6.0])
        d = bench(start, live=False)
        goal = start - [0.0, 0.0, 0.5]
        with patch.object(
            d.body, "solve", side_effect=ArithmeticError("retry a smaller dt")
        ):
            with self.assertRaises(BalanceFailure):
                d.step(goal, 0.002, rpm=0.0)
        np.testing.assert_array_equal(d.body.x, d.body.rest)
        np.testing.assert_array_equal(d.tip, start)
        self.assertEqual(d.grid.elapsed, 0.0)
        self.assertFalse(d.responses)

    def test_tube_load_is_separate_from_burr_reaction(self):
        from drillbench.studio.lamina import TOP

        start = TOP + np.array([-3.0, -1.0, 1.0])
        d = bench(start)
        for z in [-6.01, -6.03, -6.05]:
            d.mouth_at = lambda *args: (0.0, 0.0, z)
            r = d.step(start, 0.001, rpm=0.0)
        self.assertGreater(d.responses[-1].lip_n[2], 0.0)
        np.testing.assert_array_equal(r.force_n, 0.0)
        np.testing.assert_array_equal(d.robot.applied_n, 0.0)
