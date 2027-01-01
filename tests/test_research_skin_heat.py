"""Thermal transport and handoff between optical and thermal meshes (CPU)."""

from unittest import TestCase
import math
import numpy as np
from drillbench.skin import (
    Beam,
    Laser,
    Layer,
    Patch,
    Resolution,
    Spray,
    Vessel,
)
from drillbench.skin.heat import Heat, Mesh, INSULATED
from drillbench.skin.materials import BULK, THERMAL, SKIN, WALL
from drillbench.skin.reflectance import Reflectance, KNOTS
from scripts.research.skin_heat import cylinder, surface
from scripts.research.skin_view import missed


def vein():
    return Patch(
        (0.64, 0.48),
        pitch_mm=0.01,
        layers=(Layer("epidermis", 0.05), Layer("dermis", 0.34), Layer("fat", 0.09)),
        vessels=(
            Vessel(
                ((-0.25, -0.10, 0.21), (-0.04, 0.05, 0.20), (0.24, 0.08, 0.23)), 0.08
            ),
        ),
    )


def simulator(**kw):
    return Laser(
        vein(),
        device="cpu",
        rays=8192,
        resolution=Resolution(0.04, vessel_hold_s=0.002, cooldown_s=0.004),
        **kw,
    )


class ThermalTests(TestCase):
    def test_diffusion_solutions_converge_and_account_for_heat(self):
        for trial in (surface, cylinder):
            coarse, fine = (trial(h, "cpu") for h in (0.02, 0.01))
            self.assertLess(fine["max_error"], 0.002)
            self.assertLess(fine["max_error"], 0.35 * coarse["max_error"])
            self.assertLess(fine["balance"]["relative"], 1e-4)

    def test_isothermal_arrhenius_is_the_integral_of_the_rate(self):
        h = Heat(
            Mesh.uniform(THERMAL["blood"], (2, 3, 3), 0.1), device="cpu", initial_c=76.0
        )
        h.advance(0.002, bath=INSULATED)
        for k, law in enumerate((SKIN, WALL)):
            expected = 0.002 * law.rate(76.0)
            np.testing.assert_allclose(h.state()[..., k + 2], expected, rtol=3.0e-5)
        np.testing.assert_array_equal(h.temperatures(), 76.0)
        self.assertLess(h.balance()["relative"], 1.0e-12)

    def test_weaver_stoll_remains_available_as_a_comparison(self):
        heat = Heat(
            Mesh.uniform(THERMAL["dermis"], (1, 2, 2), 0.02),
            initial_c=76,
            device="cpu",
            laws=(BULK, WALL),
        )
        heat.advance(0.001, bath=INSULATED)
        for k, law in enumerate((BULK, WALL)):
            a, e = law.logarithmic
            expected = 0.001 * math.exp(a - e / 349.15)
            np.testing.assert_allclose(heat.state()[..., k + 2], expected, rtol=3e-5)

    def test_z_layers_two_half_resistances_and_no_lateral_wrap(self):
        mesh = Mesh(
            np.array([[[1.0]], [[2.0]]]),
            np.full((2, 1, 1), 4.0e6),
            0.1,
            np.array([0.04, 0.08]),
        )
        h = Heat(mesh, device="cpu")
        h.start(np.array([[[40.0]], [[30.0]]]))
        dt = 1.0e-4
        q = 1e-8 * 10 * dt / (0.02e-3 + 0.04e-3 / 2)
        h.advance(dt, bath=INSULATED)
        np.testing.assert_allclose(
            h.temperatures().ravel(),
            [40 - q / h.cap.flat[0], 30 + q / h.cap.flat[1]],
            atol=2e-6,
        )
        self.assertLess(h.balance()["relative"], 1e-6)
        t = Heat(Mesh.uniform(THERMAL["blood"], (2, 3, 4), 0.02), device="cpu")
        hot = np.full(t.mesh.shape, 33.0)
        hot[0, 0, 3] = 80
        t.start(hot)
        t.advance(t.dt, bath=INSULATED)
        self.assertEqual(t.temperatures()[0, 1, 0], 33.0)
        self.assertGreater(t.temperatures()[0, 1, 3], 33.0)

    def test_only_new_pulses_add_energy_and_reset_is_reproducible(self):
        run = simulator(air=INSULATED)
        beam = Beam(0.34, 1.5)
        first = run.fire(beam, 0.45)
        run.wait(0.015)
        heat = run.balance()
        saved = run.damage()
        self.assertAlmostEqual(heat["absorbed_j"], first.light.absorbed_j)
        self.assertLess(heat["relative"], 1.0e-5)
        self.assertGreater(saved["blood"].temperature_c.max(), 33.1)
        run.fire(beam, 0.45)
        run.wait(0.015)
        self.assertAlmostEqual(run.time_s, 0.0309)
        for name, earlier in saved.items():
            later = run.damage()[name]
            self.assertTrue((later.peak_c >= earlier.peak_c).all())
            self.assertTrue((later.max_omega >= earlier.max_omega).all())
            self.assertTrue((later.mean_conversion >= earlier.mean_conversion).all())
        self.assertGreater(run.balance()["absorbed_j"], heat["absorbed_j"])
        self.assertLess(run.balance()["relative"], 1.0e-5)
        run.reset()
        self.assertEqual(run.time_s, 0.0)
        self.assertEqual(run.shots, 0)
        self.assertEqual(run.balance()["absorbed_j"], 0.0)
        again = run.fire(beam, 0.45)
        run.wait(0.015)
        np.testing.assert_array_equal(
            again.light.quanta.numpy(), first.light.quanta.numpy()
        )
        self.assertEqual(run.balance(), heat)
        for key, value in run.damage().items():
            np.testing.assert_array_equal(value.peak_c, saved[key].peak_c)

    def test_reusing_equal_conductances_preserves_every_face_and_history(self):
        v = Vessel(((-0.32, -0.32, 0.18), (0.32, 0.32, 0.20)), 0.10)
        patch = Patch(
            (0.8, 0.8),
            layers=(Layer("epidermis", 0.06), Layer("dermis", 0.34)),
            vessels=[v],
        )
        t = Laser(patch, device="cpu", rays=2048)
        edge = t.nest.interior[1]
        self.assertTrue(0.0 < edge.uniform.numpy().mean() < 1.0)

        def once():
            t.reset()
            t.fire(Beam(0.6, 3), 0.45)
            t.wait(0.001)
            return [
                a.numpy().copy()
                for grid in (t.heat, t.nest.fine)
                for a in (grid.history, grid.t)
            ]

        cached = once()
        edge.uniform = None
        for optimised, reference in zip(cached, once()):
            np.testing.assert_array_equal(optimised, reference)

    def test_refinement_face_pairs_cancel_and_parent_receives_energy_once(self):
        run = simulator(air=INSULATED)
        n = run.nest
        self.assertIsNotNone(n)

        def junction(j, reverse):
            rows = np.repeat(np.arange(len(j.row.numpy()) - 1), np.diff(j.row.numpy()))
            cols = j.col.numpy()
            a, b = (cols, rows) if reverse else (rows, cols)
            return sorted(zip(a, b, j.g.numpy()))

        self.assertEqual(junction(n.exterior[1], False), junction(n.interior[1], True))
        light = run.fire(Beam(0.42, 1.0), 1.50).light
        self.assertLess(run.balance()["relative"], 1.0e-5)
        (x, y, z), (sx, sy, sz) = n.window
        edges = np.r_[0, np.cumsum(run.counts)]
        i, j = np.searchsorted(edges, [z, z + sz])
        f = run.factor
        coarse = light.dose_j[i:j, y // f : (y + sy) // f, x // f : (x + sx) // f]
        self.assertAlmostEqual(
            coarse.sum(), light.resolved.numpy().sum() * light.quantum_j
        )
        all_mm3 = sum(g.volume_mm3.sum() for g in run.damage().values())
        self.assertAlmostEqual(all_mm3, np.prod(run.grid.width))
        run.wait(0.100)
        self.assertLess(run.balance()["relative"], 1.0e-5)

    def test_continuing_an_exposure_through_pool_expiration(self):
        run = simulator()
        spray = Spray(
            3, 1, start_ms=5, pool_ms=3, diameter_mm=0.3, offset_mm=(0.14, 0.0)
        )
        q = run.fire(Beam(0.24, 2.0), 6, spray)
        self.assertAlmostEqual(q.start_s, 0.009)
        self.assertAlmostEqual(q.stop_s, 0.015)
        self.assertAlmostEqual(run.balance()["absorbed_j"], q.light.absorbed_j)
        run.wait(0.1)
        r = run.balance()
        for field in ("spray_j", "air_j", "pool_j"):
            self.assertGreater(r[field], 0.0)
        self.assertLess(r["relative"], 1.0e-5)
        self.assertAlmostEqual(run.time_s, 0.115)

    def test_coarsening_does_not_cool_an_isolated_uniform_volume(self):
        run = simulator(initial_c=50.0, air=INSULATED)
        run.wait(0.06)
        run.wait(0.1)
        np.testing.assert_array_equal(run.heat.temperatures(), 50.0)
        for layer in run.damage().values():
            np.testing.assert_array_equal(layer.temperature_c, 50.0)
        self.assertEqual(run.balance()["rise_j"], 0.0)

    def test_failed_validation_does_not_start_spray(self):
        r = simulator()
        for args in (
            {"wavelength_nm": 710},
            {"rays": 31},
            {"rays": 128.0},
            {"seed": -1},
            {"seed": 1.0},
        ):
            with self.assertRaises(ValueError):
                r.fire(Beam(0.2, 1.0), 2, Spray(), **args)
        with self.assertRaises(ValueError):
            r.fire(Beam(0.6, 1.0), -1.0, Spray())
        with self.assertRaises(ValueError):
            r.wait(-1.0)
        self.assertEqual(r.time_s, 0.0)
        self.assertEqual(r.shots, 0)


class SurfaceTests(TestCase):
    def test_displaced_spray_leaves_a_crescent(self):
        spray = Spray(50)
        self.assertAlmostEqual(missed(Beam(18, 1), spray), 0.0)
        self.assertGreater(missed(Beam(18, 1, tilt_deg=6), spray), 0.1)
        self.assertGreater(missed(Beam(18, 1), Spray(50, offset_mm=(2, 0))), 0.05)
        self.assertLess(spray.width(20), spray.width(50))
        self.assertAlmostEqual(spray.width(70), spray.width(80))
        s = Spray(20, center_mm=(1.2, -0.4))
        np.testing.assert_array_equal(
            s.center(Beam(0.1, 1.0, tilt_deg=10)), [1.2, -0.4]
        )

    def test_passive_picture_does_not_advance_the_clock_or_reheat(self):
        r = simulator()
        r.fire(Beam(0.32, 6.0), 1.5)
        r.wait(0.016)
        clock, shots, before = r.time_s, r.shots, r.balance()
        a = r.picture((630, 460, 550), rays=4096, seed=1931)
        b = r.picture((460, 550, 630), rays=4096, seed=1931)
        self.assertEqual(a.wavelengths_nm, (460, 550, 630))
        np.testing.assert_array_equal(a.diffuse, b.diffuse)
        self.assertLessEqual(max(a.pixel_mm), 0.05)
        self.assertEqual(a.rgb.shape, (10, 13, 3))
        self.assertEqual(a.rgb.dtype, np.uint8)
        self.assertEqual((r.time_s, r.shots, r.balance()), (clock, shots, before))
        self.assertLess(max(ledger["error"] for ledger in a.energy), 1e-12)
        r.fire(Beam(0.3, 1.0), 0.45, wavelength_nm=532)
        self.assertLess(r.balance()["relative"], 1e-5)

    def test_looking_between_two_pulses_does_not_change_the_next_dose(self):
        def train(look):
            run = simulator()
            run.fire(Beam(0.32, 5.0), 0.45, wavelength_nm=585)
            run.wait(0.01)
            if look:
                run.surface_c()
                run.damage()
                run.picture((460, 532, 630), rays=2048)
            run.wait(0.01)
            b = run.fire(Beam(0.30, 3.0, (0.06, 0)), 1.5)
            return (
                b.light.dose_j,
                b.light.vessel_j,
                run.heat.temperatures(),
                run.damage()["wall"].max_omega,
            )

        for reference, observed in zip(train(False), train(True)):
            np.testing.assert_array_equal(reference, observed)

    def test_twenty_decision_intervals_share_one_energy_and_damage_history(self):
        # Short gaps exercise each new spray while the previous film is active.
        # Only an accounting test. No physical thresholds use this small mesh.
        run = simulator()
        total = 0.0
        history = run.damage()
        for i in range(20):
            at = (0.04 * (i % 3 - 1), 0.0)
            shot = run.fire(
                Beam(0.30, 0.5, at, 6),
                (0.45, 1.5, 6, 20, 40)[i % 5],
                Spray(diameter_mm=0.35, center_mm=at),
                wavelength_nm=(532, 585, 595, 1064)[i % 4],
                rays=2048,
            )
            self.assertAlmostEqual(shot.start_s, 0.1 * i + 0.05)
            total += shot.light.absorbed_j
            run.wait(0.1 * (i + 1) - run.time_s)
            current = run.damage()
            for name, prior in history.items():
                self.assertTrue(np.all(current[name].peak_c >= prior.peak_c))
                self.assertTrue(np.all(current[name].max_omega >= prior.max_omega))
            history = current
            bill = run.balance()
            self.assertAlmostEqual(bill["absorbed_j"], total, places=10)
            self.assertLess(bill["relative"], 1e-4)
        self.assertEqual(run.shots, 20)
        self.assertAlmostEqual(run.time_s, 2.0)

    def test_an_unaltered_skin_gives_identical_probes_across_a_pulse(self):
        # After a real exposure, the optical palette permits altered
        # material even when none of the voxels reached the first level.
        sim = simulator()
        a = sim.picture((460, 595), seed=1931)
        sim.fire(Beam(0.3, 1e-6), 0.45)
        sim.wait(0.01)
        b = sim.picture((460, 595), seed=1931)
        np.testing.assert_array_equal(a.diffuse, b.diffuse)
        self.assertEqual(a.energy, b.energy)

    def test_fixed_optics_do_not_recolour_even_a_heated_tile(self):
        from drillbench.skin import Optical

        q = Patch(
            (0.24, 0.24),
            pitch_mm=0.01,
            layers=(
                Layer("epidermis", 0.08, Optical(89.3, 470, 0.79)),
                Layer("dermis", 0.1, Optical(2.4, 129, 0.79)),
            ),
        )
        sim = Laser(q, device="cpu", rays=4096)
        before = sim.picture((595,), seed=1931).diffuse.copy()
        sim.fire(Beam(0.20, 8.0), 0.45)
        np.testing.assert_array_equal(sim.picture((595,), seed=1931).diffuse, before)
        # The ms law accrues too little damage during the first 450 us.
        # Check again with the same source after diffusion through skin.
        sim.wait(0.010)
        self.assertGreater(sim.damage()["epidermis"].max_omega.item(), 1.0)
        np.testing.assert_array_equal(sim.picture((595,), seed=1931).diffuse, before)

    def test_sensor_pixels_collect_watts_before_colour_conversion(self):
        q = np.arange(24).reshape(2, 3, 4) / 24
        x = Reflectance((460, 550), (0.05, 0.05), q, 0.04, ())
        with self.assertRaises(ValueError):
            x.integrated(2)
        data = Reflectance((460, 550), (0.05, 0.05), q[:, :2], 0.04, ())
        y = data.integrated(2)
        self.assertEqual(y.pixel_mm, (0.1, 0.1))
        np.testing.assert_allclose(y.diffuse[:, 0, 0], q[:, :2, :2].mean((1, 2)))
        np.testing.assert_allclose(data.linear.mean((0, 1)), y.linear.mean((0, 1)))
        self.assertIs(data.integrated(1), data)

    def test_white_diffuser_and_single_ir_band(self):
        x = Reflectance(KNOTS, (0.05, 0.05), np.ones((len(KNOTS), 1, 1)), 0.0, ())
        np.testing.assert_allclose(x.linear, 1.0, atol=2.0e-6)
        np.testing.assert_array_equal(x.rgb, 255)
        ir = Reflectance((1064,), (0.05, 0.05), np.ones((1, 1, 1)), 0.0, ())
        with self.assertRaises(ValueError):
            _ = ir.rgb

    def test_triggering_an_optical_change_requires_a_material_law(self):
        q = Patch(
            (0.24, 0.24),
            pitch_mm=0.01,
            layers=(Layer("epidermis", 0.06), Layer("fat", 0.1)),
        )
        sim = Laser(q, device="cpu", rays=8192)
        zero = sim.picture((595,), seed=1931).diffuse
        sim.fire(Beam(0.2, 35.0), 0.45)
        turned = sim.damage()
        self.assertTrue(turned["epidermis"].outside_phase.item())
        self.assertGreater(turned["epidermis"].fraction_at_boiling.item(), 0.0)
        self.assertEqual(turned["fat"].max_omega.item(), 0.0)
        self.assertFalse(np.array_equal(sim.picture((595,), seed=1931).diffuse, zero))
        sim.reset()
        np.testing.assert_array_equal(sim.picture((595,), seed=1931).diffuse, zero)
