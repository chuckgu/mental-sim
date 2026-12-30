"""Face budgets use actual MAC flux and include changing wetted volume."""

from dataclasses import replace
import unittest
import numpy as np
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.hydraulics import Supply
from drillbench.studio.current import Chamber, Boundary, FREE
from drillbench.studio.blood import Blood
from drillbench.studio.wound import Wound, Lesion

EMPTY = Boundary(tip=(0, 0, 17), irrigation=0)


def jet():
    f = PressureFlow(Chamber(1 / 3))
    f.geometry(None, EMPTY)
    f.advance(controlled(0, 0.001))
    return f


class Transport(unittest.TestCase):
    def test_translating_slab_preserves_bounds_mass_and_total_variation(self):
        # An exact plug passes through a manufactured constant-speed conduit.
        f = jet()
        b = Blood(f)
        shape = f.box.shape
        flags = f.kind.numpy() == FREE
        x = np.arange(shape[0])[:, None, None]
        initial = ((x >= 8) & (x <= 14) & flags).astype(float)
        b.seed(initial)
        face = np.zeros((*shape, 3), np.float32)
        face[:-1, 1:-1, 1:-1, 0] = 1000 / 3
        ports = np.zeros_like(face, dtype=np.int32)
        ports[0, 1:-1, 1:-1, 0] = -1
        ports[-2, 1:-1, 1:-1, 0] = 2
        f.face.assign(face)
        f.ports.assign(ports)
        for tick in range(12):
            b.advance(0.001)
            c = b.concentration.numpy()
            self.assertGreaterEqual(c.min(), 0.0)
            self.assertLessEqual(c.max(), 1.0)
            line = c[:, 10, 10]
            self.assertLessEqual(abs(np.diff(line)).sum(), 2 + 1e-10)
            self.assertAlmostEqual(
                np.average(np.arange(len(line)), weights=line), 12 + tick, delta=1e-4
            )
        a = b.report()
        self.assertGreaterEqual(b.peak_substeps, 2)
        self.assertLess(a.relative, 1e-9)
        self.assertLess(a.volume_error, 1e-9)
        self.assertAlmostEqual(a.liquid_ml, a.initial_ml, places=10)
        self.assertLess(
            np.mean(np.abs(c[:, 10, 10] - np.roll(initial[:, 10, 10], 12))), 0.06
        )

    def test_zero_velocity_and_moving_occupancy_preserve_inventory(self):
        f = jet()
        b = Blood(f)
        c = np.where(f.kind.numpy() == FREE, 0.125, 0.0)
        b.seed(c)
        for _ in range(2):
            b.advance(0.001)
        np.testing.assert_array_equal(b.concentration.numpy(), c)
        before = b.report()
        for pose in (replace(EMPTY, tip=(0, 0, -4)), EMPTY):
            f.geometry(None, pose)
            f.advance(controlled(0, 0.001))
            b.advance(0.001)
            r = b.report()
            self.assertGreater(r.storage_ml, 0)
            self.assertLess(r.liquid_ml, before.liquid_ml)
            self.assertLess(r.relative, 1e-10)
            self.assertLess(r.volume_error, 1e-10)
            self.assertEqual(
                np.max(b.concentration.numpy()[f.kind.numpy() != FREE]), 0.0
            )
        self.assertGreater(r.displaced_ml, 0)
        self.assertGreater(r.returned_ml, 0)

    def test_meter_separates_portal_vacuum_reverse_feed_and_compliance(self):
        f = PressureFlow()
        f.geometry(None, replace(EMPTY, mouth=(2.0, 0.0, 2.0)))
        b = Blood(f)
        b.seed(np.where(f.kind.numpy() == FREE, 0.1, 0.0))
        for feed in [Supply(vacuum_mmhg=-80)] * 4 + [
            Supply(height_cm=0),
            Supply(height_cm=80),
        ]:
            x = f.drive(feed)
            b.advance(x.dt_s)
        r = b.report()
        self.assertGreater(r.aspirated_ml, 0)
        self.assertGreater(r.portal_ml, 0)
        self.assertGreater(r.reverse_ml, 0)
        self.assertGreater(r.storage_ml, 0)
        self.assertEqual(r.wall_ml, 0)
        self.assertEqual(r.vein_ml, 0)
        self.assertLess(r.relative, 1e-8)
        self.assertLess(r.volume_error, 1e-8)

    def test_pressure_coupled_source_budget_and_no_bleed_control(self):
        for pressure in (8.3, 28.0, 49.1):
            f = PressureFlow()
            x, y, z = f.box.xyz
            block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
            w = Wound(f, block, block & (z < -1.8) & (z > -4.2), Lesion(pressure))
            f.geometry(
                block & ~((x < 1.5) & (x > -0.5) & (abs(y) < 1) & (z > -4)),
                EMPTY,
                sources=w,
            )
            b = Blood(f)
            v = 0.0
            for _ in range(20):
                r = f.drive(Supply(), w.model)
                b.advance(r.dt_s)
                v += r.blood * r.dt_s / 60.0
            audit = b.report()
            self.assertLess(audit.relative, 1e-8)
            self.assertLess(audit.volume_error, 1e-8)
            self.assertAlmostEqual(audit.released_ml, v, delta=v * 1.0e-6)
            self.assertTrue(0 <= audit.min_c <= audit.max_c <= 1)
            self.assertLessEqual(audit.maximum_cfl, 0.50001)
            if pressure == 8.3:
                self.assertEqual(audit.max_c, 0)
                self.assertEqual(audit.released_ml, 0)
            else:
                self.assertGreater(audit.vein_ml, audit.wall_ml)
                self.assertGreater(audit.wall_ml, 0)
                self.assertGreater(audit.max_c, 0)
                self.assertLess(audit.max_c, 1.0)

    def test_seed_is_validated_and_cannot_reset_a_ledger(self):
        f = jet()
        b = Blood(f)
        for seed in (np.zeros(2), np.ones(f.box.shape), np.full(f.box.shape, np.nan)):
            with self.assertRaises(ValueError):
                b.seed(seed)
        b.seed(np.zeros(f.box.shape))
        with self.assertRaises(ValueError):
            b.seed(np.zeros(f.box.shape))

    def test_saturated_domain_stays_bounded_under_the_projected_face_field(self):
        # Tiny differences in total and component flux sums must not overshoot
        # saturation, even when a pure chamber starts to take in clear saline.
        f = PressureFlow()
        f.geometry(None, replace(EMPTY, mouth=(2.0, 0.0, 2.0)))
        b = Blood(f)
        b.seed(np.where(f.kind.numpy() == FREE, 1.0, 0.0))
        for _ in range(5):
            r = f.drive(Supply(vacuum_mmhg=-80))
            b.advance(r.dt_s)
        audit = b.report()
        self.assertLessEqual(audit.max_c, 1.0)
        self.assertLess(audit.relative, 1.0e-9)
        self.assertGreater(audit.aspirated_ml, 0.0)
