"""A cut commanded while the liquid runs must equal its recording exactly."""

import math
import unittest
from dataclasses import replace

import numpy as np

from drillbench.studio import bleed, live
from drillbench.studio.lamina import RADIUS, TOP, Experiment, Lamina
from drillbench.studio.occult import Control as Valves, Rig
from drillbench.studio.sweep import Script
from drillbench.studio.wet import irrigate, leave, route

THIN = Experiment(lamina=Lamina(thickness=4.0), feed=7.0, increment=1.0, width=0.0)
LIGHT = replace(bleed.DEFAULT_ACCESS, max_extinction_mm2=0.0)
PARKED = bleed.Control(mouth_mm=(3.0, 0.0, 0.8), valve=True, vacuum_mmhg=-80.0)


def begin(case=THIN, **settings):
    machine = live.Machine(case)
    return live.Entry(machine, resolution=LIGHT, **settings)


class Recording(unittest.TestCase):
    """Cut through, spin down, lift out and reach in with the tube."""

    @classmethod
    def setUpClass(cls):
        tape = irrigate(THIN, capture=False)
        cls.old = a = bleed.Entry(tape, resolution=LIGHT)
        cls.new = b = begin()
        arm = Script(route(THIN), leave(b.machine.world.dt))(b.machine.world)
        cls.seen = []
        while a.bath.time_s < 6.2 - 1.0e-9:
            inside = a.bath.time_s > 5.5
            command = replace(PARKED, mouth_mm=(0.0, 0.2, 0.7)) if inside else PARKED
            cls.seen.append((a.step(command), b.step(command, arm)))

    def test_public_observations(self):
        self.assertEqual(len(self.seen), 62)
        for old, new in self.seen:
            self.assertEqual(old, new)

    def test_every_packet(self):
        a, b = self.old.bath, self.new.bath
        n = a.cloud.end
        self.assertGreater(n, 1000)
        self.assertEqual(n, b.cloud.end)
        for key in (
            "position",
            "velocity",
            "status",
            "changed",
            "shift",
            "release_us",
            "material",
        ):
            x, y = (getattr(r.cloud, key).numpy()[:n] for r in (a, b))
            np.testing.assert_array_equal(x, y, err_msg=key)

    def test_liquid_and_blood(self):
        a, b = self.old.bath, self.new.bath
        for key in ("face", "phi", "kind", "ports"):
            x, y = (getattr(r.fluid, key).numpy() for r in (a, b))
            np.testing.assert_array_equal(x, y, err_msg=key)
        x, y = (r.blood.concentration.numpy() for r in (a, b))
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(self.old.tau, self.new.tau)
        self.assertGreater(a.wound.area_mm2, 0.0)

    def test_stages_and_ledgers(self):
        a, b = (dict(e.bath.report()) for e in (self.old, self.new))
        for key in ("through_s", "off_s", "cut_complete"):
            self.assertTrue(a[key], key)
        # The recording knows its future. The live run knows only its past.
        for r in (a, b):
            r.pop("planned_mm3")
        self.assertEqual(a, b)


class Commands(unittest.TestCase):
    def test_arm_reaches_its_target_and_stays(self):
        m = live.Machine(THIN)
        w = m.world
        start = w.drive.target - TOP
        goal = tuple(start + (1.0, -0.5, 0.6))
        part = m.run(400_000, live.Motion(goal, 5.0)(w))
        s = part.samples
        np.testing.assert_allclose(w.drive.target - TOP, goal, atol=1.0e-9)
        speed = np.linalg.norm(s["requested_mm_s"], axis=1)
        self.assertLessEqual(speed.max(), 5.0 + 1.0e-9)
        length = float(np.linalg.norm(np.subtract(goal, start)))
        self.assertAlmostEqual(float((speed * s["dt_s"]).sum()), length, places=9)
        off = np.cross(s["target_mm"] - TOP - start, np.subtract(goal, start))
        self.assertLess(np.abs(off).max(), 1.0e-9)
        self.assertEqual(s["set_rpm"].max(), 0.0)
        self.assertEqual(len(part.parcels), 0)

    def test_start_pose_and_spindle_are_settings(self):
        place = (0.0, -THIN.width / 2, RADIUS)
        plain = live.Machine(THIN)
        same = live.Machine(THIN, start_mm=place, rpm=plain.spindle)
        down = live.Motion((*place[:2], RADIUS - 0.2), 2.5, 80000.0)
        a, b = (m.run(100_000, down(m.world)).samples for m in (plain, same))
        self.assertGreater(a["removed_mm3"].sum(), 0.0)
        np.testing.assert_array_equal(a, b)
        high = live.Machine(THIN, start_mm=(0.5, 0.0, 4.0), rpm=0.0)
        np.testing.assert_allclose(high.start - TOP, (0.5, 0.0, 4.0))
        self.assertEqual(high.spindle, 0.0)
        s = high.run(20_000, live.Motion()(high.world)).samples
        self.assertEqual((s["rpm"].max(), s["load_n"].max()), (0.0, 0.0))

    def test_still_burr_catches_under_the_wall_of_the_pass_before(self):
        """Cutting pushes the burr aside, to the other side on the way back."""
        a, b = (-1.2, -0.9), (1.2, 0.9)
        m = live.Machine(start_mm=(*a, RADIUS + 0.2), rpm=80000.0)
        w = m.world

        def go(xy, z, speed, rpm, seconds=4.0):
            goal = np.array((*xy, RADIUS + z))
            command = live.Motion(tuple(goal), speed, rpm)(w)
            end = m.elapsed_us + round(seconds * 1.0e6)
            while m.elapsed_us < end and math.dist(w.drive.tip - TOP, goal) > 0.06:
                m.run(m.elapsed_us + 20_000, command)
            return w.drive.tip[2] - TOP[2] - RADIUS

        for start, end, z in ((a, b, -0.75), (b, a, -1.5), (a, b, -2.85)):
            go(start, z, 1.0, 80000.0)
            go(end, z, 2.0, 80000.0)
        self.assertLess(go(b, 2.0, 6.5, 0.0, 1.0), -2.7)
        self.assertGreater(w.drive.last.load_n, 5.0)
        self.assertGreater(go(b, 2.0, 6.5, 80000.0, 1.5), 1.9)

    def test_invalid_commands(self):
        for bad in (
            dict(speed_mm_s=7.1),
            dict(speed_mm_s=-1.0),
            dict(rpm=-1.0),
            dict(rpm=1.0e6),
            dict(target_mm=(0.0, np.nan, 0.0)),
            dict(target_mm=(0.0, 0.0)),
        ):
            with self.assertRaises(ValueError):
                live.Motion(**bad)
        e = begin()
        with self.assertRaises(ValueError):
            e.step(replace(PARKED, drill_stop=True), live.Motion())
        with self.assertRaises(ValueError):
            e.step(PARKED, iter(()))

    def test_liquid_cannot_pass_the_cut(self):
        e = begin()
        with self.assertRaisesRegex(ValueError, "not reached"):
            e.bath.advance(0.1, PARKED)


class Stages(unittest.TestCase):
    def test_restarted_spindle_takes_back_the_end(self):
        e = begin()
        b = e.bath
        up = tuple(e.machine.world.drive.target - TOP + (0.0, 0.0, 1.0))
        for _ in range(3):
            e.step(PARKED, live.Motion(up, 3.0, 0.0))
        self.assertIsNotNone(b.off_s)
        self.assertEqual(b.cloud.end, 0)
        self.assertIsNotNone(b.clear_tick)
        e.step(PARKED, live.Motion(rpm=80000.0))
        self.assertIsNone(b.off_s)
        self.assertIsNone(b.cleared_s)
        for _ in range(3):
            e.step(PARKED, live.Motion())
        self.assertGreater(b.off_s, 0.4)
        self.assertEqual(b.report()["packets"], 0)

    def test_both_valves_close_on_command(self):
        e = begin(circuit=Rig(r_out=0.143))
        shut = Valves(mouth_mm=(3.0, 0.0, 0.8), irrigation=False)
        for _ in range(3):
            e.step(shut, live.Motion(rpm=80000.0))
        r = e.bath.last_flow
        self.assertEqual((r.inlet, r.suction), (0.0, 0.0))
        self.assertLess(e.bath.fluid.pressure, 20.0)

    def test_budget_is_checked_before_anything_changes(self):
        machine = live.Machine(THIN)
        e = live.Entry(machine, resolution=LIGHT, packets=100)
        down = tuple(e.bath.tip0 - (0.0, 0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "More powder"):
            for _ in range(20):
                e.step(PARKED, live.Motion(down, 2.5, 80000.0))
        self.assertLessEqual(e.bath.issued, 100)
        self.assertTrue((e.bath.source.time_s[e.bath.issued :] > 1000.0).all())


if __name__ == "__main__":
    unittest.main()
