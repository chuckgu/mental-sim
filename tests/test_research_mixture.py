"""Physical controls for the lagged effective-property comparison."""

import unittest
import numpy as np
from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.reflection import Reflected
from drillbench.studio.mixture import Mixture
from drillbench.studio.saline import RHO, GRAVITY, NU
from drillbench.studio.cut import GRAIN_KG_M3
from scripts.research.vortex import EMPTY
from scripts.research.property_study import comparison, PHASES, PRIMARY


class MixtureTests(unittest.TestCase):
    def test_no_solids_is_identical_to_the_reflected_solver(self):
        from scripts.research.momentum import EMPTY as jet

        a, b = Reflected(), Mixture()
        for bc in (
            jet,
            Boundary(rpm=80000.0),
            Boundary(mouth=(3.0, 0.0, 1.0), suction=120.0),
        ):
            for _ in range(4):
                a.update(None, bc)
                b.update(None, bc)
            np.testing.assert_array_equal(a.face.numpy(), b.face.numpy())
            np.testing.assert_array_equal(a.phi.numpy(), b.phi.numpy())

    def test_static_stratification_against_hydrostatics(self):
        box = Chamber(1 / 3)
        f = Mixture(box)
        phi = np.broadcast_to(np.where(box.xyz[2] < 0.0, 0.2, 0.0), box.shape)
        f.suspended.assign(np.rint(phi / f.scale).astype(np.int64))
        for i in range(32):
            f.update(None, EMPTY)
        c = tuple(np.array(box.shape) // 2)
        rho = 1 + (GRAIN_KG_M3 / RHO - 1) * 0.2
        self.assertAlmostEqual(
            float(f.inverse.numpy()[11, 11, 11, 2]), 1.0 / rho, places=5
        )
        self.assertAlmostEqual(
            float(f.viscosity.numpy()[11, 11, 11, 2]),
            (1.0 - 0.2 / 0.64) ** (-1.6),
            places=5,
        )
        p = f.pressure_over_density()[c[0], c[1], :]
        low = -np.diff(p[3 : c[2] - 3]) / box.pitch
        self.assertLess(abs(low.mean() / (GRAVITY * (rho - 1)) - 1), 0.02)
        self.assertLess(
            abs(np.diff(p[c[2] + 4 : -3]).mean()) / box.pitch,
            0.02 * GRAVITY * (rho - 1),
        )
        self.assertEqual(f.check().wall_leak, 0.0)

    def test_pairwise_excess_viscosity_is_conservative_and_dissipative(self):
        f = Mixture()
        f.update(None, EMPTY)
        arr = f.star.numpy().copy()
        u = np.array([15.0, -31.0])
        for start in (10, 11):
            arr[:] = 0.0
            arr[start : start + 2, 12, 15, 0] = u
            f.star.assign(arr)
            inv = f.inverse.numpy().copy()
            inv[start : start + 2, 12, 15, 0] = [1.0, 0.75]
            f.inverse.assign(inv)
            mu = np.ones_like(inv)
            mu[start : start + 2, 12, 15, 0] = 40.0
            f.viscosity.assign(mu)
            f.pair(0, start % 2, 0.001)
            new = f.star.numpy()[start : start + 2, 12, 15, 0]
            mass = np.array([1.0, 1.0 / 0.75])
            self.assertAlmostEqual(new @ mass, u @ mass, places=4)
            self.assertLess(new**2 @ mass, u**2 @ mass)
            exact = (u[0] - u[1]) * np.exp(-0.001 * NU / f.box.pitch**2 * 39.0 * 1.75)
            self.assertAlmostEqual(new[0] - new[1], exact, places=4)

    def test_extreme_but_allowed_concentration_at_moving_solid(self):
        f = Mixture()
        pattern = np.zeros(f.box.shape, dtype=np.int64)
        pattern[16:28, 15:30, 25:34] = int(0.60 / f.scale)
        f.suspended.assign(pattern)
        for i in range(35):
            f.update(
                None,
                Boundary(
                    tip=(0.0, 0.0, 1.65 + i * 0.035),
                    rpm=80000.0,
                    mouth=(3.0, 0.0, 1.0),
                    suction=120.0,
                ),
            )
        r = f.check()
        self.assertLessEqual(r.peak_divergence, 1.01)
        self.assertLess(r.relative, 1.0e-6)
        self.assertEqual(r.wall_leak, 0.0)

    def test_uniform_shear_mode_decay(self):
        # Unidirectional u(z), no advection. Repeatedly advance the exact
        # viscosity substep used before pressure projection. Inspect the
        # centre line far from the lateral ends.
        f = Mixture()
        f.update(None, EMPTY)
        k = 4 * np.pi / 16.0
        z = f.box.xyz[2].ravel()[1:-1]
        mode = np.sin(k * (z + 8.0))
        x, y, _ = f.box.shape
        for phi in (0.2, 0.4, 0.55):
            f.suspended.fill_(round(phi / f.scale))
            u = np.zeros((*f.box.shape, 3), np.float32)
            u[1:-2, 1:-1, 1:-1, 0] = mode
            f.drift.assign(u)
            for _ in range(80):
                f._predict(EMPTY, 0.001)
                f.drift.assign(f.star)
            measured = f.star.numpy()[x // 2, y // 2, 1:-1, 0]
            rho = 1 + (GRAIN_KG_M3 / RHO - 1) * phi
            nu = NU * (1.0 - phi / 0.64) ** (-1.6) / rho
            target = mode * np.exp(-nu * k * k * 0.08)
            error = np.linalg.norm(measured - target) / np.linalg.norm(target)
            self.assertLess(error, 0.02)

    def test_switch_is_explicit_and_never_reaches_viscosity_singularity(self):
        from drillbench.studio.bath import Resolution

        params = dict(reflected=True, hindered_n=4.48, outlet_mm=0.65)
        self.assertNotEqual(
            Resolution(**params).engine, Resolution(**params, feedback=True).engine
        )
        with self.assertRaises(ValueError):
            Resolution(**params, feedback=True, fill=0.64)
        with self.assertRaises(ValueError):
            Resolution(feedback=True)

    def test_deposits_do_not_enter_effective_fluid_mass(self):
        from drillbench.studio.cloud import Source, DEPOSITED, SUSPENDED
        from drillbench.studio.particles import Particles
        from drillbench.studio.capacity import Packing

        f = Mixture()
        f.update(None, EMPTY)
        p = Particles(
            f,
            Source(
                np.zeros(3),
                np.zeros((3, 3)),
                np.zeros((3, 3)),
                np.full(3, 0.055),
                np.array([2000.0, 2000.0, 980.0]),
                np.full(3, 0.1 * f.box.pitch**3),
                np.array([0, 0, 1]),
            ),
        )
        p.end = 3
        p.status.assign(np.array([DEPOSITED, SUSPENDED, SUSPENDED], np.int32))
        packing = Packing(p, exponent=4.48)
        f.bind(packing.concentration)
        packing.enforce(f.kind)
        self.assertAlmostEqual(f.suspended.numpy().sum() * f.scale, 0.1)
        self.assertAlmostEqual(packing.concentration.total.numpy().sum() * f.scale, 0.2)


class InterfacialWaves(unittest.TestCase):
    def test_bulk_frequency_in_a_closed_box(self):
        from scripts.research.interfacial import wave

        for fraction in (0.1, 0.25):
            with self.subTest(phi=fraction):
                r = wave(fraction)
                self.assertLess(r["relative_error"], 0.05)
                self.assertLess(r["mass_error"], 1.0e-6)
                self.assertGreater(r["damping_s"], 0.0)
                self.assertLess(r["launch_relative_error"], 0.05)
                self.assertLess(r["fit_residual"], 0.1)
                self.assertAlmostEqual(r["amplitude_mm"][0], 0.8, places=5)
                self.assertLess(min(r["amplitude_mm"]), -0.3)
                self.assertEqual(r["duration_s"], 3.0)


class Decision(unittest.TestCase):
    def test_matched_source_and_signal_relative_to_timing(self):
        def series(delta):
            return {
                i: dict(release="abc", **{key: float(i) + delta for key in PRIMARY})
                for i in PHASES
            }

        base = series(0.0)
        self.assertFalse(comparison(base, series(1.0))["floor_mm3"]["exceeds"])
        self.assertTrue(comparison(base, series(10.0))["floor_mm3"]["exceeds"])
        bad = series(10.0)
        bad[1]["release"] = "changed"
        with self.assertRaisesRegex(ValueError, "source"):
            comparison(base, bad)
        with self.assertRaisesRegex(ValueError, "paired"):
            comparison(base, {})


class NinthGrid(unittest.TestCase):
    def test_same_packet_different_fraction_of_cell(self):
        from scripts.research.property_packets import size_statistics

        v = np.array([0.0001, 0.00047, 0.0006])
        a, b = [size_statistics(v, n) for n in (3, 9)]
        self.assertAlmostEqual(a["median_mm3"], 0.00047)
        self.assertAlmostEqual(b["mean_mm3"], v.mean())
        self.assertAlmostEqual(b["max_cell_fraction"], 27 * a["max_cell_fraction"])
        self.assertAlmostEqual(b["cell_mm3"], (1.0 / 9) ** 3)
        self.assertAlmostEqual(b["median_cell_fraction"], 0.00047 * 729)
        with self.assertRaises(ValueError):
            size_statistics(np.array([0.001]), 9)
