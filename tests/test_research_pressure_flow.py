"""The circuit acts through open MAC faces, with compliance kept separate."""

from dataclasses import replace
import unittest
from unittest import mock
from weakref import ref
import numpy as np

from drillbench.engine import wp
from drillbench.studio.blood import Blood
from drillbench.studio.hydraulics import Supply
from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.mixture import Mixture
from drillbench.studio.pressure_flow import PressureFlow, controlled, abrupt
from drillbench.studio.wound import Lesion, Wound

EMPTY = Boundary(tip=(0.0, 0.0, 17.0), mouth=(0.0, 0.0, 0.05), irrigation=0.0)


class PressureCarrier(unittest.TestCase):
    def test_measured_open_area_controls_partial_suction(self):
        results = []
        box = Chamber(1 / 3)
        x, y, z = box.xyz
        for edge in (1.0, 0.0, -1.0):
            stock = (x > edge) & (z < 0) & (abs(y) < 1.1)
            f = PressureFlow(box)
            f.geometry(stock, EMPTY)
            result = f.drive(Supply(vacuum_mmhg=-80.0), dt=0.001)
            self.assertAlmostEqual(f.outward.sum(), 0.0, delta=2.0e-5)
            self.assertLess(f.flux_error, 1.0e-6)
            self.assertEqual(f.leak(), 0.0)
            self.assertLessEqual(f.peak, 1.0)
            self.assertAlmostEqual(result.storage, f.outward[3], delta=1.0e-5)
            results.append(result)
        self.assertEqual(results[0].open_fraction, 1.0)
        self.assertTrue(0.0 < results[1].open_fraction < 1.0)
        self.assertEqual(results[2].open_fraction, 0.0)
        self.assertEqual(results[2].suction, 0.0)
        self.assertGreater(results[0].suction, results[1].suction)
        self.assertLess(results[0].storage, 0.0)
        self.assertGreater(results[-1].seal_mn, 21.0)

    def test_compliance_fills_and_returns_volume_and_accepts_reverse_inlet(self):
        f = PressureFlow(Chamber())
        f.geometry(None, EMPTY)
        for k in range(12):
            r = f.drive(Supply(vacuum_mmhg=-40.0 if k < 6 else None), dt=0.001)
            self.assertAlmostEqual(r.inlet, -f.outward[0], delta=1.0e-5)
            self.assertAlmostEqual(r.outlet, f.outward[1], delta=1.0e-5)
            self.assertAlmostEqual(r.suction, f.outward[2], delta=1.0e-5)
            self.assertEqual(k < 6, r.storage < 0.0)
            self.assertLess(f.flux_error, 1.0e-6)
        r = f.drive(Supply(height_cm=0.0), dt=0.001)
        self.assertLess(r.inlet, 0.0)
        self.assertGreater(f.outward[0], 0.0)
        self.assertAlmostEqual(sum(f.outward), 0.0, delta=2.0e-5)

    def test_subpercent_ramps_and_step_change_use_different_pressure_history(self):
        self.assertFalse(abrupt(100.0, 100.999, 0.001))
        self.assertTrue(abrupt(100.0, 101.0, 0.001))
        self.assertTrue(abrupt(100.0, 100.6, 0.0005))
        self.assertFalse(abrupt(0.0, 0.0, 0.001))
        self.assertTrue(abrupt(0.0, 0.1, 0.001))
        f = PressureFlow(Chamber())
        f.geometry(None, EMPTY)
        history = []
        for x in (170.0, 170.0, 171.0, 172.0, 180.0, 180.0, 180.0):
            f.advance(controlled(x, 0.001))
            history.append(f.theta)
        self.assertEqual(history, [0.0, 0.0, 0.9, 0.9, 0.9, 0.0, 0.9])
        self.assertEqual((f.skipped, f.steps), (3, 7))
        self.assertAlmostEqual(f.skip_fraction, 3 / 7)
        f.geometry(None, replace(EMPTY, rpm=10000.0))
        f.advance(controlled(180.0, 0.001))
        f.advance(controlled(180.0, 0.001))
        self.assertEqual(f.theta, 0.0)
        self.assertGreater(f.last_dt, 0.0)
        self.assertTrue(np.isfinite(f.pressure_over_density()).all())

    def test_meter_counts_transverse_storage_and_circuit_step_is_grid_limited(self):
        f = PressureFlow(Chamber(1 / 6))
        f.geometry(None, EMPTY)
        with self.assertRaises(ValueError):
            f.drive(Supply(), dt=0.001)
        with self.assertRaises(TypeError):
            f.update(None, EMPTY)
        result = f.drive(Supply(vacuum_mmhg=-80.0))
        self.assertEqual(result.dt_s, 0.0005)
        x = f.check()
        self.assertLess(x.relative, 1.0e-6)
        self.assertAlmostEqual(x.storage, result.storage, delta=1e-5)
        self.assertLessEqual(x.peak_divergence, 1.01)
        self.assertEqual(x.wall_leak, 0)
        self.assertEqual(x.wall, 0)
        self.assertEqual(x.vein, 0)

    def test_unsteady_pressure_budget_and_rotating_core_on_both_grids(self):
        from scripts.research.pressure_bench import jet, driven_vortex
        from drillbench.studio.pressure_flow import carrier_interval

        for n in (3, 6):
            with self.subTest(cells_per_mm=n):
                dt = carrier_interval(Chamber(1 / n))
                j = jet(n, dt)
                self.assertEqual((j["planes"], j["samples"]), (10 * n + 1, 41))
                self.assertEqual(j["skip"], 2)
                self.assertGreaterEqual(j["min_core"], 0.90)
                self.assertGreaterEqual(j["min_forward"], 0.90)
                self.assertLessEqual(j["max_forward"], 1.10)
                self.assertGreaterEqual(j["min_balance"], 0.90)
                self.assertLessEqual(j["max_balance"], 1.10)
                self.assertGreaterEqual(j["min_pressure_corr"], 0.90)
                self.assertLess(j["flux_error"], 1e-6)
                self.assertEqual(j["leak"], 0)
                v = driven_vortex(n, dt)
                self.assertEqual(v["skip"], 2)
                self.assertLess(abs(v["relative_to_quiescent"]), 0.05)


class HostReads(unittest.TestCase):
    """Waiting for the device must not set the pace of a liquid step."""

    def bleeding(self, ahead=None):
        """Yield after each step of a wound that bleeds, first without suction."""
        f = PressureFlow()
        x, y, z = f.box.xyz
        block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
        wound = Wound(f, block, block & (z < -1.8) & (z > -4.2), Lesion(28.0))
        hole = (x < 1.5) & (x > -0.5) & (abs(y) < 1) & (z > -4)
        f.geometry(block & ~hole, EMPTY, sources=wound)
        blood = Blood(f)
        for k in range(24):
            if ahead is not None:
                f.rounds = ahead(k)
            r = f.drive(Supply(vacuum_mmhg=None if k < 12 else -80.0), wound.model)
            blood.advance(r.dt_s)
            yield f, blood

    def moving(self, ahead=None):
        """A prescribed carrier that rests, runs, and rests again."""
        f = Mixture()
        for k in range(18):
            if ahead is not None:
                f.rounds = ahead(k)
            q = 120.0 if 6 <= k < 12 else 0.0
            f.update(None, Boundary(mouth=(3.0, 0.0, 1.0), suction=q, irrigation=q))
            yield f, None

    def test_one_read_per_step_with_and_without_blood(self):
        read = wp.array.numpy
        for run in (self.bleeding, self.moving):
            seen = []

            def numpy(a):
                seen.append(a)
                return read(a)

            with mock.patch.object(wp.array, "numpy", numpy):
                counts = []
                for _ in run():
                    counts.append(len(seen))
                    seen.clear()
            # A change of flow needs more rounds than the step before it.
            self.assertLessEqual(np.mean(np.array(counts[3:]) > 1), 0.4, counts)

    def test_carrier_does_not_keep_the_blood_solver_alive(self):
        f = PressureFlow()
        f.geometry(None, EMPTY)
        b = Blood(f)
        b.seed(np.zeros(f.box.shape))
        gone = ref(b)
        del b
        self.assertIsNone(gone())
        f.drive(Supply())

    def test_rounds_sent_ahead_never_change_the_accepted_field(self):
        for run in (self.bleeding, self.moving):
            sweeps = []
            pairs = zip(run(lambda k: k % 8 + 1), run(lambda k: 1), strict=True)
            for (a, x), (b, y) in pairs:
                self.assertEqual((a.iterations, a.peak), (b.iterations, b.peak))
                sweeps.append(a.iterations)
                for k in ("phi", "face", "velocity", "counts"):
                    np.testing.assert_array_equal(
                        getattr(a, k).numpy(), getattr(b, k).numpy(), k
                    )
                np.testing.assert_array_equal(a.flux, b.flux)
                if x is not None:
                    for k in ("concentration", "volume"):
                        np.testing.assert_array_equal(
                            getattr(x, k).numpy(), getattr(y, k).numpy(), k
                        )
            self.assertGreater(len(set(sweeps[1:])), 1, sweeps)
            if x is not None:
                self.assertGreater(x.report().released_ml, 0.0)
                self.assertEqual(x.report(), y.report())
