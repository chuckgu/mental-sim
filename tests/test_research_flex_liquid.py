"""Small, unscored pre-opened fixtures for the coupled aperture boundary."""

from unittest import TestCase
import numpy as np


def aperture(name="dura", tool="ball", device=None):
    from drillbench.studio import live
    from drillbench.studio.lamina import TOP, RADIUS
    from drillbench.studio.actuation import Robot
    from drillbench.studio.servo import Drive
    from drillbench.studio.flex_window import Window
    from drillbench.studio.flex_liquid import Entry

    m = live.Machine(rpm=0.0)
    w = m.world
    g = w.grid
    x, y = [a - c for a, c in zip(g.axes[:2], TOP[:2], strict=True)]
    hole = x[:, None] ** 2 + y[None, :] ** 2 < 2.35**2
    g.solid[hole] = False
    w.columns[hole] = False
    m.openings.unsealed[hole] = 0
    bed = Window(6.0, name)
    if tool == "ball":
        # A mechanical test of the first millimetres beyond a known opening.
        start = TOP + np.array([0.08, 0.12, RADIUS - bed.floor_mm + 0.004])
    else:
        start = TOP + np.array([2.7, -2.7, 3.0])
    w.drive = Drive(g, start, robot=Robot(start), axis=(0.0, 0.0, -1.0))
    w.drive.rpm = w.drive.set_rpm = 0.0
    m.start = start
    return Entry(m, window=bed, device=device, packets=2000)


class LiquidContact(TestCase):
    def test_pressing_moves_cells_seen_by_water_and_does_not_create_blood(self):
        from drillbench.studio.live import Motion
        from drillbench.studio.occult import Control
        from drillbench.studio.lamina import RADIUS, TOP

        e = aperture()
        bath = e.bath
        b = bath.window.body
        f = bath.fluid
        before = f.solid.numpy().copy()
        self.assertLess(f.box.lower[2], -9)
        m = Motion((0.08, 0.12, RADIUS - 6.88), 5.0, 0.0)
        e.drive_until(80000, Control(), m)
        self.assertAlmostEqual(bath.time_s, 0.08)
        self.assertGreater(b.peak_mm, 0.08)
        self.assertGreater(len(e.machine.world.drive.responses), 0)
        self.assertGreater(bath.changed, 0)
        self.assertFalse(bath.pending)
        np.testing.assert_array_equal(b.x, bath.points)
        current = f.solid.numpy().astype(bool)
        np.testing.assert_array_equal(current, bath._stock(bath.tick()))
        self.assertTrue((before & ~current).any())
        np.testing.assert_array_equal(bath.inlet.room.numpy(), bath.window.space(f.box))
        v = bath.window.parts(f.box, bath.points)[-1][0]
        np.testing.assert_allclose(v - TOP, b.x, atol=1.0e-12)
        self.assertLess(f.flux_error, 1.0e-6)
        self.assertLess(bath.blood.report().relative, 1.0e-6)
        self.assertEqual(bath.report()["blood_ml"], 0.0)

    def test_suction_obeys_measured_motion_and_releases_load_with_valve(self):
        from drillbench.studio.occult import Control
        from drillbench.studio.live import Motion

        e = aperture(tool="tube")
        bath = e.bath
        d = e.machine.world.drive
        p = (0.0, 0.0, -6.3)
        bath.motion.tool.mouth = p
        bath._refresh()
        tool = Control(valve=True, vacuum_mmhg=-20.0, mouth_mm=(0.0, 0.0, -6.58))
        e.drive_until(4000, tool, Motion())
        self.assertAlmostEqual(bath.motion.mouth[2], -6.5, places=10)
        self.assertLess(bath.last_flow.open_fraction, 1.0)
        self.assertTrue(any(r.lift_n > 0 for r in d.responses))
        self.assertGreater(bath.window.body.peak_mm, 0)
        self.assertLessEqual(bath.mouth_error_mm, 1.0e-8)
        e.drive_until(8000, Control(mouth_mm=p), Motion())
        self.assertAlmostEqual(bath.motion.mouth[2], p[2])
        self.assertEqual(d.responses[-1].lift_n, 0.0)
        self.assertEqual(bath.last_flow.suction, 0.0)
        self.assertLess(bath.fluid.flux_error, 1.0e-6)
        self.assertFalse(bath.pending)
        self.assertAlmostEqual(bath.report()["time_s"], 0.008)

    def test_no_op_motion_issues_no_tissue_updates(self):
        from drillbench.studio.live import Motion
        from drillbench.studio.occult import Control

        e = aperture("ligament", "tube")
        e.drive_until(4000, Control(), Motion())
        self.assertFalse(e.machine.world.drive.responses)
        self.assertEqual(e.bath.changed, 0)
        self.assertFalse(e.bath.pending)
        self.assertEqual(e.bath.window.body.peak_mm, 0.0)
        self.assertLess(e.bath.fluid.flux_error, 1.0e-6)
