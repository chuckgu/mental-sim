"""Mechanical, kinematic and unit checks independent of legacy replay."""

from dataclasses import replace
from math import pi
import unittest
import numpy as np

from drillbench.studio.cut import Layer, Mechanism
from drillbench.studio.fragments import COARSE_MM
from drillbench.studio.milling import Mill, CuttingGrid
from drillbench.studio.contact_law import frozen


AXIS = np.array([0.0, 0.0, 1.0])


def block(material=Layer.CORTEX, h=1 / 3, mill=None):
    centers = np.arange(-12, 13) * h
    axes = (centers, centers, np.arange(-12, 13) * h + 0.5 * h)
    mask = np.broadcast_to(axes[2] < 0, (25,) * 3)
    return CuttingGrid(
        axes, mask.astype("f"), np.full(mask.shape, material), mill or Mill()
    )


def engage(material=Layer.CORTEX, *, rpm=40000, feed=4, steps=45):
    g = block(material)
    pos = np.array([0.08, 0.05, 1.65 + g.h * 0.01])
    result = []
    for _ in range(steps):
        new = pos - [0, 0, feed * 0.002]
        event = g.advance(pos, new, AXIS, rpm, 0.002)
        event.validate()
        result.append(event)
        pos = new
    return g, result


class Cutting(unittest.TestCase):
    def test_zero_spin_stores_and_returns_work_in_intact_stock(self):
        g = block()
        before = g.field.copy()
        start = np.array([0.0, 0.0, 2.0])
        end = np.array([0.0, 0.0, 1.1])
        press = g.advance(start, end, AXIS, 0, 0.1)
        hold = g.advance(end, end, AXIS, 0, 0.1)
        release = g.advance(end, start, AXIS, 0, 0.1)
        for e in (press, hold, release):
            e.validate()
            self.assertEqual(e.removed_mm3, 0)
            self.assertEqual(e.drive_j, 0)
            self.assertEqual(e.heat_j, 0)
        self.assertGreater(press.feed_j, 0)
        self.assertGreater(hold.normal_n, 0)
        self.assertAlmostEqual(press.feed_j, -release.feed_j)
        np.testing.assert_array_equal(before, g.field)

    def test_homogeneous_fixed_engagement_analytic_relaxation(self):
        # A single occupied voxel off axis with exactly half the volume engaged.
        h = 1 / 3
        axes = tuple(np.arange(-6, 7) * h for _ in range(3))
        i = (9, 6, 6)
        mask = np.zeros((13,) * 3, dtype="f")
        mask[i] = 1
        mill = Mill(diameter=2.0, plate=False)
        g = CuttingGrid(axes, mask, np.full(mask.shape, Layer.CORTEX), mill)
        p = np.zeros(3)
        rpm = 40000
        dt = 0.002
        n = 7
        steps = [g.advance(p, p, AXIS, rpm, dt) for _ in range(n)]
        expected = 0.5 * h**3 * (1 - np.exp(-n * dt * rpm / (60 * mill.turns)))
        self.assertAlmostEqual(sum(e.removed_mm3 for e in steps), expected, places=12)
        speed = 2 * pi * rpm / 60000
        u, ratio, shear = frozen(mill.law).fields(0.0, speed)
        rubbing = shear * speed * h * h * dt
        for e in steps:
            e.validate()
            self.assertAlmostEqual(e.drive_j, u * e.removed_mm3 + rubbing, places=12)
            self.assertAlmostEqual(e.torque_nm, e.tangential_n * 1e-3, places=12)
            self.assertAlmostEqual(-e.force_n[1], e.tangential_n, places=12)
            self.assertAlmostEqual(-e.force_n[0], e.normal_n, places=12)
            self.assertGreaterEqual(e.normal_n, e.tangential_n * ratio)
            self.assertEqual(e.feed_j, 0)

    def test_removal_rotor_torque_heat_and_mass(self):
        g, rows = engage()
        cut = sum(e.removed_mm3 for e in rows)
        self.assertGreater(cut, 0)
        self.assertAlmostEqual(cut, g.wear.sum() * g.h**3, places=12)
        self.assertAlmostEqual(
            cut, sum(e.mineral_mm3 + e.marrow_mm3 for e in rows), places=12
        )
        self.assertGreater(sum(e.heat_j for e in rows), 0)
        self.assertGreater(sum(e.kinetic_j for e in rows), 0)
        self.assertGreater(sum(e.fracture_j for e in rows), 0)
        self.assertGreater(max(e.torque_nm for e in rows), 0)
        self.assertTrue(any(np.linalg.norm(e.force_n) > 0 for e in rows))
        for e in rows:
            self.assertLessEqual(e.torque_nm, g.mill.torque_limit(e.rpm) + 1e-12)
            self.assertLess(abs(e.residual_j), 1e-10)
            self.assertAlmostEqual(
                e.drive_j, e.rpm * 2 * pi / 60 * e.dt_s * e.torque_nm
            )
        self.assertLess(max(g.wear.flat), 1 + 1e-12)
        self.assertGreaterEqual(min(g.wear.flat), 0)

    def test_layer_force_and_particle_effects_in_real_contact(self):
        def measured(mat, **kwargs):
            g, rows = engage(mat, **kwargs)
            p = np.concatenate([r.parcels for r in rows])
            volume = p["volume_mm3"]
            coarse = volume[p["diameter_mm"] >= COARSE_MM].sum() / volume.sum()
            self.assertTrue((p["layer"] == mat).all())
            return sum(r.tangential_n for r in rows), coarse

        c, t, b = [
            measured(x) for x in (Layer.CORTEX, Layer.TRANSITION, Layer.TRABECULAR)
        ]
        self.assertGreater(c[0], t[0])
        self.assertGreater(t[0], b[0])
        self.assertLess(c[1], t[1])
        self.assertLess(t[1], b[1])
        self.assertGreater(measured(Layer.CORTEX, feed=7)[1], c[1])
        self.assertGreater(measured(Layer.CORTEX, rpm=20000)[1], c[1])

    def test_unsupported_plate_and_deep_impact_are_separate(self):
        g = block()
        mask = np.zeros_like(g.field)
        mask[:, :, 11] = 1
        mill = replace(g.mill, strength_mpa=1.0)
        p = np.array([0.0, 0.0, 1.30])
        results = []
        for option in [False, True]:
            plate = CuttingGrid(g.axes, mask, g.layers, replace(mill, plate=option))
            step = plate.advance(p + [0, 0, 0.01], p, AXIS, 40000, 0.002)
            step.validate()
            results.append(step)
        a, b = results
        self.assertNotIn(Mechanism.PLATE, a.parcels["mode"])
        self.assertIn(Mechanism.PLATE, b.parcels["mode"])
        self.assertGreater(b.removed_mm3, a.removed_mm3)
        crack = g.advance(p + [0, 0, 0.2], p, AXIS, 8000, 0.002)
        self.assertIn(Mechanism.CRACK, crack.parcels["mode"])
        crack.validate()

    def test_bad_parameters_do_not_mutate_stock(self):
        g = block()
        for patch in [
            dict(diameter=0),
            dict(rpm=-1),
            dict(turns=0),
            dict(edges=0),
            dict(stall_nm=np.inf),
            dict(resistance=0),
            dict(law="size:speed"),
        ]:
            with self.assertRaises(ValueError):
                Mill(**patch)
        for p, q, axis, rpm, dt in [
            ([0, 0, 0], [0, 0, 0], [0, 0, 0], 500, 0.002),
            ([0, 0, np.nan], [0, 0, 0], AXIS, 500, 0.002),
            ([0, 0, 0], [0, 0, 0], AXIS, -100, 0.002),
            ([0, 0, 0], [0, 0, 0], AXIS, 500, 0),
        ]:
            with self.assertRaises(ValueError):
                g.advance(p, q, axis, rpm, dt)
        self.assertFalse(g.wear.any())

    def test_fractional_contact_to_breakthrough(self):
        from scripts.research.breakthrough import coupon

        for name in ("size:bite", "size-slip:speed"):
            coarse = coupon(name)
            fine = coupon(name, h=1 / 6, dt=0.001)
            for row in (coarse, fine):
                self.assertEqual(row["first_break"]["support"], "clamped")
                self.assertGreater(row["plate_mineral_mm3"], 0)
                self.assertAlmostEqual(
                    row["through_s"], row["first_break"]["time_s"], places=9
                )
                self.assertLess(abs(row["stock_residual_mm3"]), 1e-10)
                self.assertLess(abs(row["volume_residual_mm3"]), 1e-10)
                self.assertLess(abs(row["work_residual_j"]), 1e-10)
            self.assertLess(abs(coarse["through_s"] - fine["through_s"]), 0.005)

    def test_motor_budget_reduces_volume_before_force(self):
        p0 = np.array([0.0, 0.0, 1.65])
        p1 = np.array([0.0, 0.0, 1.30])
        data = []
        for watts in (60, 90, 120):
            mill = Mill(max_power_w=watts)
            g = block(mill=mill)
            e = g.advance(p0, p1, AXIS, 80000, 0.002)
            self.assertGreater(g.utilization, 1.0)
            self.assertAlmostEqual(e.drive_j / e.dt_s, watts, places=9)
            self.assertLessEqual(e.torque_nm, 0.030)
            self.assertAlmostEqual(e.removed_mm3, g.wear.sum() * g.h**3, places=12)
            data.append(e.removed_mm3)
        self.assertLess(data[0], data[1])
        self.assertLess(data[1], data[2])
        with self.assertRaises(ValueError):
            Mill(max_power_w=120.1)
        self.assertAlmostEqual(Mill(max_power_w=120).torque_limit(10000), 0.03)
