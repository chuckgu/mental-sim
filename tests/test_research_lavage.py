"""The carrier and mechanics are shared by all suction policies."""

import unittest
import numpy as np
from drillbench.studio.current import Boundary, Fluid, Chamber
from drillbench.studio.cloud import Source, DEPOSITED, ASPIRATED, EXITED
from drillbench.studio.particles import Particles
from drillbench.studio.turbidity import Meter, clarity
from drillbench.studio.lavage import Suction, recovery, Observation, policy


class Commands(unittest.TestCase):
    def test_action_controls(self):
        loc = (3.0, 1.0, 0.8)
        for v in (0.0, 30.0, 85.0, 120.0):
            self.assertEqual(Suction(loc, True, v).flow, v)
            self.assertEqual(Suction(loc, False, v).flow, 0.0)
        for args in [
            (None, True, 10.0),
            ((0, 1, 2), True, -1.0),
            (loc, True, np.nan),
            ((np.inf, 0, 1), True, 0.0),
            (loc, 1, 90.0),
            ((0, 1, -8), False, 0.0),
            (loc, True, 180.0),
        ]:
            with self.assertRaises(ValueError):
                Suction(*args)

    def test_recovery_requires_hold_and_reports_censoring(self):
        t = np.arange(11) / 10
        s = np.array([1.0, 0.7, 0.4, 0.95, 0.95, 0.6, 0.9, 0.91, 0.91, 0.95, 0.94])
        self.assertAlmostEqual(recovery(t, s, 0.2), 0.4)
        self.assertIsNone(recovery(t[:9], s[:9], 0.2))
        self.assertEqual(recovery(t, s, 0.6), 0.0)


class Sight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        box = Chamber()
        cls.f = Fluid(box)
        cls.open = np.zeros(box.shape, bool)
        cls.f.update(cls.open, Boundary(irrigation=0.0, tip=(6.0, 0.0, 1.65)))
        x = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
        v = np.zeros((2, 3))
        src = Source(
            np.zeros(2),
            x,
            v,
            np.full(2, 0.02),
            np.array([2000.0, 980.0]),
            np.array([0.001, 0.005]),
            np.array([0, 1]),
        )
        cls.p = Particles(cls.f, src)
        cls.p.end = 2
        cls.m = Meter(cls.p)

    def test_uniform_water_column(self):
        from drillbench.studio.turbidity import WIDTH, FOCAL, K, SIZE, CAM

        box = self.f.box
        self.f.update(self.open, Boundary(irrigation=0.0, tip=(6.0, 0.0, 1.65)))
        x, y, z = np.broadcast_arrays(*box.xyz)
        choose = (abs(x) < 7.0) & (abs(y) < 7.0) & (z > 0.0) & (z < 3.0)
        xyz = np.column_stack((x[choose], y[choose], z[choose]))
        n = len(xyz)
        source = Source(
            np.zeros(n),
            xyz,
            np.zeros_like(xyz),
            np.full(n, 0.02),
            np.full(n, 2000.0),
            np.full(n, box.pitch**3 * 0.001),
            np.zeros(n, dtype=int),
        )
        p = Particles(self.f, source)
        p.end = n
        p.status.zero_()
        i = WIDTH // 2
        tau = Meter(p).observe()[i, i]
        slope = 0.5 * (1.0 + K * 2 / WIDTH**2) / (FOCAL * WIDTH / SIZE)
        ray = CAM.axes[2] + slope * (CAM.axes[0] + CAM.axes[1])
        length = 3.0 * np.linalg.norm(ray) / abs(ray[2])
        self.assertAlmostEqual(tau[0], 3.0 * length * 0.001 / 0.02, places=5)
        self.assertEqual(tau[1], 0.0)

    def test_only_suspended_and_in_front_of_opaque_material(self):
        self.f.update(self.open, Boundary(irrigation=0.0, tip=(6.0, 0.0, 1.65)))
        for state in (DEPOSITED, ASPIRATED, EXITED):
            self.p.status.assign(np.array([state, state], np.int32))
            self.assertEqual(clarity(self.m.observe()), 1.0)
        self.p.status.assign(np.array([0, 0], np.int32))
        t = self.m.observe()
        self.assertLess(clarity(t), 1.0)
        self.assertGreater(t[:, :, 0].max(), 0.0)
        np.testing.assert_allclose(t[:, :, 0] * 5, t[:, :, 1], atol=1.0e-5)
        self.f.update(
            np.broadcast_to(abs(self.f.box.xyz[2]) < 0.34, self.f.box.shape),
            Boundary(irrigation=0.0, tip=(6.0, 0.0, 1.65)),
        )
        self.assertEqual(clarity(self.m.observe()), 1.0)


class PolicyChecks(unittest.TestCase):
    def test_late_only_changes_timing(self):
        for rpm in (0.0, 80000.0):
            obs = Observation(0.1, (0.0, -0.7, 0.0), rpm, 1.0, 0.2, 0.0, Suction())
            near = policy("beside", obs)
            late = policy("late", obs)
            self.assertEqual(near.mouth_mm, late.mouth_mm)
            self.assertEqual(late.on, rpm == 0.0)
            self.assertTrue(near.on)
            self.assertIsNone(policy("none", obs).mouth_mm)
            self.assertNotEqual(policy("portal", obs).mouth_mm, near.mouth_mm)
            self.assertEqual(near.strength_ml_min, late.strength_ml_min)


class Perturbations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drillbench.studio.wet import record, Experiment

        cls.tape = record(Experiment(width=0.0), h=0.5, capture=False)

    def test_paired_bins_and_ejection(self):
        from drillbench.studio.wet_variation import vary, VARIATIONS
        from drillbench.studio.cloud import release

        r = self.tape.trial
        ref = release(r)
        for name, item in VARIATIONS.items():
            p, energy = vary(r, item)
            np.testing.assert_array_equal(p.time_s, ref.time_s)
            np.testing.assert_array_equal(p.position_mm, ref.position_mm)
            self.assertAlmostEqual(p.volume_mm3.sum(), ref.volume_mm3.sum())
            self.assertLess(energy["max_residual_j"], 1.0e-12)
            self.assertGreater(energy["heat_j"], 0.0)
            if name == "base":
                np.testing.assert_array_equal(p.velocity_mm_s, ref.velocity_mm_s)
                np.testing.assert_array_equal(p.diameter_mm, ref.diameter_mm)
                np.testing.assert_array_equal(p.volume_mm3, ref.volume_mm3)
            if item.slip == 1.0:
                feed = r.samples["velocity_mm_s"][
                    np.searchsorted(r.samples["time_s"], p.time_s)
                ]
                np.testing.assert_allclose(
                    p.velocity_mm_s - feed,
                    40 * (ref.velocity_mm_s - feed),
                    atol=1.0e-10,
                )

    def test_collision_is_rejected_before_stepping(self):
        from drillbench.studio.lavage import Lavage

        s = Lavage(self.tape)
        for mouth in ((0.0, 0.0, 2.0), (0.0, 1.0, -1.0), (3.0, 0.0, -0.2)):
            with self.assertRaises(ValueError):
                s.step(Suction(mouth, False, 0.0))
            self.assertEqual(s.observe().time_s, 0.0)
        a = s.step(Suction((3.0, 0.0, 0.8), True, 60.0))
        self.assertAlmostEqual(a.aspirated_ml, 0.10, places=5)
        b = s.step(Suction((3.0, 0.0, 0.8), False, 60.0))
        self.assertAlmostEqual(a.aspirated_ml, b.aspirated_ml)
        self.assertFalse(b.previous.on)


class CaptureTest(unittest.TestCase):
    def test_entry_history_is_observational(self):
        f = Fluid(Chamber())
        f.update(
            np.zeros(f.box.shape, bool),
            Boundary(mouth=(4.0, 0.0, 1.0), suction=120.0),
            reset=True,
        )
        s = Source(
            np.zeros(2),
            np.array([[4.0, 0.0, 0.95], [4.0, 0.0, 0.80]]),
            np.zeros((2, 3)),
            np.full(2, 0.015),
            np.full(2, 2000.0),
            np.ones(2),
            np.zeros(2, dtype=int),
        )
        reference = Particles(f, s)
        reference.advance(0.0, 0.01, 0.001)
        draw = Particles(f, s)
        draw.record_arrivals()
        draw.advance(0.0, 0.01, 0.001)
        np.testing.assert_array_equal(reference.status.numpy(), [ASPIRATED, ASPIRATED])
        for a, b in (
            (reference.position, draw.position),
            (reference.status, draw.status),
            (reference.changed, draw.changed),
            (reference.velocity, draw.velocity),
        ):
            np.testing.assert_array_equal(a.numpy(), b.numpy())
        points = draw.arrivals(np.array([0, 1]))
        np.testing.assert_array_equal(points[:, -1], draw.position.numpy())
        np.testing.assert_allclose(points[:, -1, 2], 1.0, atol=1.0e-5)
        self.assertGreater(np.linalg.norm(np.diff(points, axis=1), axis=2).max(), 0.0)
        self.assertLessEqual(
            np.linalg.norm(np.diff(points, axis=1), axis=2).max(), 0.15001
        )
