"""Advection of liquid enthalpy uses the existing blood and pressure clock."""

from dataclasses import replace
import unittest
import numpy as np
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.hydraulics import Supply
from drillbench.studio.current import Boundary, FREE
from drillbench.studio.blood import Blood
from drillbench.studio.wound import Wound, Lesion
from drillbench.studio.thermometry import Tissue, PROPERTIES
from drillbench.studio.enthalpy import Carrier


EMPTY = Boundary(tip=(0, 0, 17), irrigation=0)


def jet(device=None):
    f = PressureFlow(device=device)
    f.geometry(None, EMPTY)
    f.advance(controlled(0, 0.001))
    return f


def prepared(f=None, c=0.125, device=None):
    f = f or jet(device)
    b = Carrier(f)
    free = f.kind.numpy() == FREE
    b.seed(np.where(free, c, 0.0))
    return f, b, free


def channel(f):
    shape = f.box.shape
    u = np.zeros((*shape, 3), np.float32)
    u[:-1, 1:-1, 1:-1, 0] = 1000 / 3
    key = np.zeros_like(u, dtype=np.int32)
    key[0, 1:-1, 1:-1, 0] = -1
    key[-2, 1:-1, 1:-1, 0] = 2
    f.face.assign(u)
    f.ports.assign(key)


class EnergyTransport(unittest.TestCase):
    def test_heat_pulse_follows_the_same_plug_without_changing_blood(self):
        for pure in (0.0, 1.0):
            f, b, free = prepared(c=pure)
            x = np.arange(free.shape[0])[:, None, None]
            hot = free & (x >= 8) & (x <= 14)
            field = np.where(hot, 85.0, 25.0)
            h = b.warm(25.0, initial_c=field)
            channel(f)
            for tick in range(12):
                b.advance(0.001)
                theta = h.temperature.numpy()
                self.assertGreaterEqual(theta.min(), 25.0 - 1e-10)
                self.assertLessEqual(theta.max(), 85.0 + 1e-10)
                line = theta[:, 10, 10] - 25
                self.assertAlmostEqual(
                    np.average(np.arange(len(line)), weights=line),
                    12 + tick,
                    delta=1e-4,
                )
                self.assertLessEqual(np.abs(np.diff(line)).sum(), 120 + 1e-8)
            self.assertLess(b.report().relative, 1e-8)
            e = b.energy()
            self.assertLess(e.relative, 1e-8)
            p = PROPERTIES[Tissue.BLOOD if pure else Tissue.WATER]
            self.assertAlmostEqual(
                e.initial_j,
                60 * hot.sum() * f.box.pitch**3 * p.capacity_j_mm3_k,
                places=9,
            )
            self.assertAlmostEqual(e.liquid_j, e.initial_j, places=8)

    def test_closing_and_reopening_moving_cells_uses_the_heat_buffer(self):
        f, b, _ = prepared()
        h = b.warm(20.0, initial_c=53.0)
        for pose in (replace(EMPTY, tip=(0.0, 0.0, -4.0)), EMPTY):
            f.geometry(None, pose)
            f.advance(controlled(0, 0.001))
            b.advance(0.001)
            e = b.energy()
            self.assertLess(e.relative, 1e-9)
            self.assertGreater(e.displaced_j, 0)
            self.assertGreater(e.storage_j, 0)
            self.assertAlmostEqual(e.liquid_j + e.storage_j, e.initial_j, places=8)
            theta = h.temperature.numpy()
            self.assertGreaterEqual(theta.min(), 20.0 - 1e-10)
            self.assertLessEqual(theta.max(), 53.0 + 1e-10)
        self.assertGreater(e.returned_j, 0.0)
        self.assertGreater(b.report().returned_ml, 0.0)

    def test_reversed_feed_suction_portal_and_storage_each_carry_heat_once(self):
        f = PressureFlow()
        f.geometry(None, replace(EMPTY, mouth=(2.0, 0.0, 2.0)))
        _, b, _ = prepared(f)
        b.warm(20.0, initial_c=65.0)
        for feed in [Supply(vacuum_mmhg=-80)] * 5 + [
            Supply(height_cm=0),
            Supply(height_cm=80),
        ]:
            q = f.drive(feed)
            b.advance(q.dt_s)
        e = b.energy()
        self.assertGreater(e.portal_j, 0.0)
        self.assertGreater(e.aspirated_j, 0.0)
        self.assertGreater(e.reverse_j, 0.0)
        self.assertGreater(e.storage_j, 0.0)
        self.assertLess(e.relative, 1e-9)
        self.assertLess(b.report().relative, 1e-8)

    def test_both_perfused_openings_are_37_degree_sources(self):
        def trial(cls, active):
            f = PressureFlow()
            x, y, z = f.box.xyz
            block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
            w = Wound(f, block, block & (z < -1.8) & (z > -4.2), Lesion(49.1))
            f.geometry(
                block & ~((x < 1.5) & (x > -0.5) & (abs(y) < 1) & (z > -4)),
                EMPTY,
                sources=w,
            )
            b = cls(f)
            if active:
                b.warm(25.0)
            for _ in range(12):
                q = f.drive(Supply(), w.model)
                b.advance(q.dt_s)
            return b, b.report()

        a, ref = trial(Blood, False)
        for warm in (False, True):
            b, r = trial(Carrier, warm)
            self.assertEqual(ref, r)
            for name in ("volume", "concentration"):
                np.testing.assert_array_equal(
                    getattr(a, name).numpy(), getattr(b, name).numpy()
                )
            if warm:
                e = b.energy()
                for species in ("wall", "vein"):
                    released = getattr(r, species + "_ml")
                    expected = (
                        released * 1e3 * 12 * PROPERTIES[Tissue.BLOOD].capacity_j_mm3_k
                    )
                    self.assertGreater(expected, 0.0)
                    self.assertAlmostEqual(
                        getattr(e, species + "_j"), expected, places=10
                    )
                self.assertLess(e.relative, 1e-8)
                self.assertLessEqual(b.heat.temperature.numpy().max(), 37 + 1e-9)
            else:
                self.assertIsNone(b.heat)

    def test_isothermal_mixture_and_source_on_cpu(self):
        f, b, _ = prepared(device="cpu")
        h = b.warm(37.0)
        for _ in range(2):
            q = f.drive(Supply())
            b.advance(q.dt_s)
        np.testing.assert_array_equal(h.temperature.numpy(), 37.0)
        self.assertEqual(b.energy().relative, 0.0)

    def test_refuse_restart_invalid_temperature_and_duplicate_attachment(self):
        f, b, _ = prepared()
        for t in (float("nan"), 38.0, 0.0):
            with self.assertRaises(ValueError):
                b.warm(t)
        for t in (24.0, 101.0, float("nan")):
            with self.assertRaises(ValueError):
                b.warm(25.0, initial_c=t)
        self.assertIsNone(b.heat)
        with self.assertRaises(RuntimeError):
            b.energy()
        b.warm(25.0)
        with self.assertRaises(RuntimeError):
            b.warm(25.0)

    def test_late_activation_preserves_pending_blood_and_temperature_across_mixed_front(
        self,
    ):
        def run(warm):
            f = PressureFlow()
            f.geometry(None, replace(EMPTY, mouth=(3.0, 0.0, 3.0)))
            x, y, z = f.box.xyz
            c = np.where(f.kind.numpy() == FREE, (np.sin(x * 2) + 1.0) * 0.5, 0.0)
            b = Carrier(f)
            b.seed(c)
            for _ in range(2):
                q = f.drive(Supply(vacuum_mmhg=-80))
                b.advance(q.dt_s)
            self.assertIsNotNone(b.pending)
            if warm:
                b.warm(25.0, initial_c=np.where(x * y * z < 0.0, 25.0, 100.0))
            for i in range(14):
                q = f.drive(Supply(height_cm=50 + 2 * (i % 3)))
                b.advance(q.dt_s)
                if warm and i % 4 == 0:
                    self.assertLess(b.energy().relative, 1e-8)
            return b, b.report()

        cold, ref = run(False)
        hot, r = run(True)
        self.assertEqual(ref, r)
        for key in ("concentration", "volume"):
            np.testing.assert_array_equal(
                getattr(hot, key).numpy(), getattr(cold, key).numpy()
            )
        theta = hot.heat.temperature.numpy()
        self.assertGreaterEqual(theta.min(), 25.0 - 1e-9)
        self.assertLessEqual(theta.max(), 100.0 + 1e-9)
        self.assertLess(hot.energy().relative, 1e-8)

    def test_constant_temperature_does_not_depend_on_mixture(self):
        f = jet()
        x, y, z = f.box.xyz
        f, b, free = prepared(f, c=np.clip(0.4 + 0.15 * x, 0, 1))
        h = b.warm(25.0, initial_c=60.0)
        channel(f)
        for _ in range(8):
            b.advance(0.001)
        interior = free & (x > 0) & (x < 7)
        np.testing.assert_allclose(
            h.temperature.numpy()[interior], 60.0, rtol=0, atol=1e-11
        )
        self.assertLess(b.energy().relative, 1e-9)
        self.assertGreater(b.energy().portal_j, 0.0)
