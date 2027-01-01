"""Finite water, condensation and optical memory on CPU."""

from unittest import TestCase
import math

import numpy as np

from drillbench.engine import wp
from drillbench.skin import (
    Beam,
    Boundary,
    Bubbles,
    Laser,
    Layer,
    Optical,
    Patch,
    Resolution,
    Thermal,
    Vessel,
)
from drillbench.skin.heat import Heat, Mesh, LATENT_J_KG, INSULATED
from drillbench.skin.photons import Transport, _scatter, _Voids
from scripts.research.skin_phase import plateau
from scripts.research.skin_response import Source


def strip(**options):
    p = Patch(
        (0.64, 0.48),
        pitch_mm=0.01,
        layers=(Layer("epidermis", 0.05), Layer("dermis", 0.34), Layer("fat", 0.09)),
        vessels=(
            Vessel(
                ((-0.25, -0.10, 0.21), (-0.04, 0.05, 0.20), (0.24, 0.08, 0.23)), 0.08
            ),
        ),
    )
    return Laser(
        p,
        rays=8192,
        device="cpu",
        resolution=Resolution(0.04, cooldown_s=0.004, vessel_hold_s=0.002, **options),
    )


class Enthalpy(TestCase):
    def test_uniform_heating_exhausts_the_finite_inventory_then_resumes(self):
        q = plateau(steps=500)
        self.assertLess(abs(q["duration_s"] - q["measured_duration_s"]), q["dt_s"])
        self.assertGreater(q["end_c"], 100.0)
        self.assertLess(q["maximum_error_c"], 0.003)
        self.assertAlmostEqual(q["latent_final_j"] / q["capacity_j"], 1, places=6)
        self.assertLess(q["budget"]["relative"], 1e-4)

    def test_evaporation_and_condensation_work_in_both_directions(self):
        # Half of the local water vapourises. A fixed temperature sink
        # then draws exactly half of that latent energy at constant T.
        m = Thermal(0.5, 4e6, water_kg_m3=100)
        mesh = Mesh.uniform(m, (1, 1, 1), 0.1)
        t = Heat(mesh, device="cpu", boiling_c=120, initial_c=20)
        latent = 0.5 * m.water_kg_m3 * LATENT_J_KG * 1e-12
        joules = latent + m.capacity * 100 * 1e-12
        t.advance(
            1e-3, light=Source(np.full(mesh.shape, joules), "cpu"), bath=INSULATED
        )
        self.assertEqual(t.temperatures().item(), 120.0)
        self.assertAlmostEqual(t.latent_j() / latent, 1.0, places=5)
        bath = Boundary(math.inf, 20.0)
        draw_w = 100 * 2 * m.k * 1e-4
        t.advance(0.5 * latent / draw_w, bath=bath)
        self.assertEqual(t.temperatures().item(), 120.0)
        self.assertAlmostEqual(t.latent_j() / latent, 0.5, places=5)
        t.advance(latent / draw_w, bath=bath)
        self.assertEqual(t.latent_j(), 0.0)
        self.assertLess(t.temperatures().item(), 120.0)
        self.assertLess(t.balance()["relative"], 1e-5)
        self.assertGreater(t.phase.vapor.numpy()[0, 1], 0.0)
        t.reset()
        self.assertFalse(t.phase.vapor.numpy().any())

    def test_dry_material_passes_through_the_switch_temperature(self):
        mesh = Mesh.uniform(Thermal(0.5, 4e6), (1, 1, 1), 0.1)
        a = Heat(mesh, device="cpu", boiling_c=100)
        a.advance(1e-5, light=Source(np.full(mesh.shape, 4e-4), "cpu"), bath=INSULATED)
        self.assertAlmostEqual(a.temperatures().item(), 133, places=4)
        self.assertEqual(a.latent_j(), 0.0)
        with self.assertRaises(ValueError):
            Heat(mesh, device="cpu", boiling_c=10)
        with self.assertRaises(ValueError):
            Thermal(0.5, 4e6, water_kg_m3=-1)

    def assert_mass(self, sim):
        q = sim.damage()
        ledger = sim.balance()
        current = sum(data.vapor_mg.sum() for data in q.values())
        self.assertAlmostEqual(
            current * 1e-6 * LATENT_J_KG, ledger["latent_j"], delta=1e-9
        )
        self.assertLess(ledger["relative"], 1e-4)
        for data in q.values():
            self.assertTrue((data.vapor_mg <= data.cell_peak_sum_mg).all())
            self.assertTrue((data.fraction_dried <= data.fraction_at_boiling).all())
            self.assertTrue((data.fraction_at_boiling <= 1.0).all())
        return q["blood"]

    def test_mixed_cells_and_refinement_never_double_count_steam(self):
        for margin in (0.05, None):
            run = strip(vessel_margin_mm=margin)
            run.fire(Beam(0.44, 12.0), 0.5)
            now = self.assert_mass(run)
            self.assertGreater(now.vapor_mg.sum(), 0.0)
            self.assertEqual(now.vapor_mg.shape, (2,))
            run.wait(0.0045)
            warm = self.assert_mass(run)
            if margin is not None:
                self.assertGreater(warm.vapor_mg.sum(), 0.0)
                self.assertFalse(run._dirty)
            run.wait(0.12)
            cold = self.assert_mass(run)
            self.assertEqual(cold.vapor_mg.sum(), 0.0)
            self.assertTrue((cold.cell_peak_sum_mg >= now.cell_peak_sum_mg).all())
            self.assertTrue((cold.fraction_at_boiling >= now.fraction_at_boiling).all())
            run.reset()
            self.assertEqual(run.damage()["blood"].cell_peak_sum_mg.sum(), 0.0)

    def test_observation_does_not_move_the_phase_front_or_change_the_next_pulse(self):
        def repeat(observe):
            run = strip()
            section = ((-0.28, -0.10), (0.28, 0.10)) if observe else None
            first = run.fire(Beam(0.44, 12.0), 0.5, section=section)
            for delay in (0.004, 0.045):
                run.wait(delay)
                if observe:
                    run.damage()
                    run.picture((595,), rays=2048)
                    run.surface_c()
            q = run.fire(Beam(0.42, 7.0), 0.5)
            self.assert_mass(run)
            if observe:
                self.assertGreaterEqual(len(first.section.times_ms), 10)
                self.assertTrue(np.isfinite(first.section.temperature_c).all())
                self.assertTrue(np.isfinite(first.section.omega).all())
            return (
                q.light.quanta.numpy(),
                q.light.resolved.numpy(),
                run.heat.state(),
                run.heat.phase.vapor.numpy(),
                run.nest.fine.phase.vapor.numpy(),
                run.damage()["wall"].samples.omega,
            )

        for x, y in zip(repeat(False), repeat(True)):
            np.testing.assert_array_equal(x, y)


@wp.kernel
def _draw(v: _Voids, material: wp.vec4, mu: wp.array(dtype=float)):
    i = wp.tid()
    a = (float(i) + 0.5) / float(mu.shape[0])
    u = _scatter(wp.vec3(0.0, 0.0, 1.0), v.start, material, a, 0.44, v)
    mu[i] = u[2]


class Scatter(TestCase):
    def test_short_random_stream_preserves_every_packet_after_regrouping(self):
        from scripts.research.skin_fixture import field, thickness

        # Same initial ten-draw orbit as primary 5065258 in the 16 mm
        # 650 nm reference (seed 2039). It used to run to 262144 steps.
        p = Patch(
            (16.0, 16.0),
            pitch_mm=2.0,
            dz_mm=0.01,
            melanin=field,
            epidermis_mm=thickness,
        )
        sim = Laser(p, device="cpu", resolution=None)

        def sample(compact):
            sim.grid._compact = compact
            sim.grid._minimum_queue = 1
            photo = sim.picture((650,), rays=32, seed=1559118628)
            self.assertLess(photo.energy[0]["error"], 1e-12)
            return photo

        plain = sample(False)
        resumed = sample(True)
        self.assertEqual(plain.energy, resumed.energy)
        np.testing.assert_array_equal(plain.diffuse, resumed.diffuse)

    def test_zero_loading_rayleigh_limit_and_full_series(self):
        self.assertEqual(Bubbles(fraction=0.0).at(595).scattering_cm, 0.0)
        m = 1.0 / 1.37
        # A finite radius has an O(x²) correction to the Rayleigh
        # limit. Halving x must quarter the discrepancy.
        errors = []
        for radius in (0.001, 0.0005, 0.00025):
            x = 2 * np.pi * 1.37 * radius * 1000 / 595
            rayleigh = (8 / 3) * x**4 * ((m * m - 1) / (m * m + 2)) ** 2
            exact = Bubbles(radius).at(595).efficiency
            errors.append(1.0 - exact / rayleigh)
            self.assertAlmostEqual(
                exact / rayleigh, 1 + 1.2 * (m * m - 2) / (m * m + 2) * x**2, delta=2e-8
            )
        self.assertLess(errors[-1], 1e-5)
        self.assertAlmostEqual(errors[0] / errors[1], 4.0, delta=0.001)
        self.assertAlmostEqual(errors[1] / errors[2], 4.0, delta=0.001)
        # Independent nonabsorbing-sphere reference, miepython 3.0.2.
        a = Bubbles().at(595)
        self.assertAlmostEqual(a.efficiency, 2.2924986258265614, places=10)
        self.assertAlmostEqual(a.g, 0.8930108631277272, places=10)
        self.assertAlmostEqual(a.scattering_cm, 3 * 100 * a.efficiency / (4 * 0.5))
        self.assertTrue((np.diff(a.quantiles) >= 0).all())
        self.assertAlmostEqual(
            np.trapezoid(a.quantiles, dx=1 / (len(a.quantiles) - 1)), a.g, places=5
        )
        with self.assertRaises(ValueError):
            Bubbles(0)
        with self.assertRaises(ValueError):
            Bubbles(0.5, 1.0)

    def test_mixture_samples_the_full_void_distribution_and_host(self):
        a = Bubbles().at(585)
        for s in (0.0, a.scattering_cm, 3 * a.scattering_cm):
            base = [Optical(80.0, s, 0.7)]
            m = Transport(np.zeros((1, 1, 1), np.uint16), 0.05, base, device="cpu")
            m.palette(base, voids=a)
            sample = wp.empty(16384, dtype=float, device="cpu")
            v = wp.vec4(*m.coeff.numpy()[1])
            wp.launch(_draw, dim=sample.size, inputs=[m.voids, v, sample], device="cpu")
            probability = a.scattering_cm / (a.scattering_cm + s)
            self.assertAlmostEqual(
                sample.numpy().mean(),
                probability * a.g + (1.0 - probability) * 0.7,
                delta=1e-4,
            )
            if s == 0:
                np.testing.assert_allclose(
                    sample.numpy(),
                    0.5 * (a.quantiles[1:] + a.quantiles[:-1]),
                    atol=2e-6,
                )

    def test_optical_memory_is_local_even_after_condensation_and_without_omega(self):
        # No Arrhenius model. Only water and its phase history can change optics.
        p = Patch(
            (0.32, 0.32),
            pitch_mm=0.01,
            layers=(
                Layer("epidermis", 0.08, thermal=Thermal(0.26, 4e6, water_kg_m3=650)),
            ),
        )
        sim = Laser(p, rays=16384, device="cpu")
        before = sim.picture((585,), seed=524)
        sim.fire(Beam(0.14, 25), 0.5)
        sim.wait(0.08)
        epi = sim.damage()["epidermis"]
        self.assertEqual(epi.vapor_mg.sum(), 0.0)
        self.assertGreater(epi.fraction_at_boiling.item(), 0.0)
        self.assertLess(epi.fraction_at_boiling.item(), 1.0)
        self.assertEqual(epi.max_omega.item(), 0.0)
        after = sim.picture((585,), seed=524)
        self.assertFalse(np.array_equal(before.diffuse, after.diffuse))
        self.assertLess(after.energy[0]["error"], 1e-12)
        boiled = sim.grid.labels.numpy() >= sim.grid.voids.start
        self.assertEqual(boiled.mean(), epi.fraction_at_boiling.item())
        sim.reset()
        np.testing.assert_array_equal(
            sim.picture((585,), seed=524).diffuse, before.diffuse
        )
