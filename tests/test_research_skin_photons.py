"""Small CPU checks of transport, geometry, public inputs and scoring."""

from unittest import TestCase
import math

import numpy as np

from drillbench.skin import Beam, Layer, Optical, Patch, Thermal, Vessel
from drillbench.skin.materials import properties
from drillbench.skin.photons import Transport, entry, slab


class Photons(TestCase):
    def test_flat_air_interface_and_snell(self):
        q, u = entry(Beam(1, 1), 1.5)
        self.assertAlmostEqual(q, 0.04)
        self.assertEqual(u, (0.0, 0.0, 1.0))
        q, u = entry(Beam(1.0, 1.0, tilt_deg=30.0, azimuth_deg=90.0), 1.5)
        self.assertGreater(q, 0.04)
        self.assertAlmostEqual(u[1], 0.5 / 1.5)
        self.assertAlmostEqual(np.linalg.norm(u), 1.0)
        t = slab(Optical(0, 0, 0), 0.25, index=1.5, rays=65536, device="cpu")
        # Incoherent reflections between both boundaries.
        self.assertAlmostEqual(t["total_reflection"], 2 * 0.04 / 1.04, delta=0.004)
        self.assertEqual(t["absorbed"], 0.0)
        self.assertLess(t["error"], 1e-12)

    def test_tilt_projects_an_ellipse_without_creating_energy(self):
        a = Beam(0.6, 2.0, (0.1, -0.1), 60)
        field = Transport(
            np.zeros((1, 40, 40), np.uint16),
            0.05,
            [Optical(0, 0, 0.1)],
            index=1.37,
            device="cpu",
        )
        shot = field.shoot(a, 32768)
        self.assertEqual(shot.pixels_mm, (0.05, 0.05))
        self.assertAlmostEqual(shot.incident_j, Beam(0.6, 2.0).energy_j)
        m = shot.incident_map_j / shot.incident_j
        v = (np.arange(40) - 19.5) * 0.05
        x, y = np.meshgrid(v, v)
        self.assertAlmostEqual((x * m).sum(), 0.10, delta=0.008)
        self.assertAlmostEqual((y * m).sum(), -0.10, delta=0.008)
        self.assertAlmostEqual(((x - 0.1) ** 2 * m).sum(), 0.60**2 / 4, delta=0.003)
        self.assertAlmostEqual(((y + 0.1) ** 2 * m).sum(), 0.30**2 / 4, delta=0.001)
        self.assertAlmostEqual(shot.top_j.sum(), shot.specular_j)
        self.assertAlmostEqual(shot.absorbed_j, 0.0, places=14)
        spill = field.shoot(Beam(1.4, 1.0, (0.5, 0.0)), 65536)
        area = 0.7**2 * math.acos(0.5 / 0.7) - 0.5 * math.sqrt(0.7**2 - 0.5**2)
        self.assertAlmostEqual(spill.outside_j, area / 100, delta=0.00006)
        self.assertAlmostEqual(
            spill.incident_map_j.sum() + spill.outside_j, spill.incident_j
        )
        self.assertAlmostEqual(spill.specular_map_j.sum(), spill.specular_j)
        self.assertEqual(spill.absorbed_j, 0)
        self.assertLess(spill.fractions()["error"], 1e-12)
        with self.assertRaises(ValueError):
            field.shoot(a, 64, sides="wrap")

    def test_beer_and_lambert_through_two_absorbers_and_vacuum(self):
        v = np.array([0, 1, 2], np.uint16)[:, None, None]
        t = Transport(
            v,
            0.05,
            [Optical(0, 0, 0), Optical(191, 0, 0), Optical(191, 0, 0)],
            plane=True,
            index=1.0,
            device="cpu",
        )
        shot = t.shoot(Beam(1.0, 1.0), rays=65536)
        stats = shot.fractions()
        self.assertEqual(shot.dose_j[0, 0, 0], 0)
        self.assertAlmostEqual(stats["transmitted"], math.exp(-1.91), delta=0.006)
        self.assertAlmostEqual(
            shot.dose_j[1, 0, 0] / shot.dose_j[2, 0, 0], math.exp(0.955), delta=0.06
        )
        self.assertAlmostEqual(shot.absorbed_j, shot.dose_j.sum(), places=14)

    def test_cached_heterogeneous_tiles_splitting_and_replay(self):
        # A vacuum above a scatterer, with a different material inside
        # some tiles, exercises both sides of the tracking rate boundary.
        labels = np.zeros((16, 16, 24), np.uint16)
        labels[2:] = 1
        labels[3:11, :, 11:15] = 2
        m = [Optical(0, 0, 0), Optical(8, 90, 0.72), Optical(50, 20, 0.8)]
        t = Transport(
            labels,
            (0.05, 0.05, 0.025),
            m,
            index=1.32,
            device="cpu",
            aggregate_xy=2,
            counts_z=[2] * 8,
            regions=[-1, -2, 0],
        )

        def sample():
            return t.shoot(Beam(0.4, 1.0), rays=16384, seed=95, branches=(0.25, 0.36))

        q = sample()
        self.assertEqual(q.shape, (8, 8, 12))
        self.assertEqual(len(t.population), 3)
        f = q.fractions()
        self.assertGreater(f["side"], 0.0)
        self.assertGreater(f["diffuse"], 0.0)
        self.assertAlmostEqual(q.top_j.sum() / q.incident_j, f["total_reflection"])
        self.assertAlmostEqual(q.epidermis_j.sum() + q.vessel_j.sum(), q.absorbed_j)
        b = sample()
        np.testing.assert_array_equal(q.quanta.numpy(), b.quanta.numpy())
        np.testing.assert_array_equal(q.exits, b.exits)
        q2 = t.shoot(Beam(0.4, 1.0), rays=16384, seed=95)
        self.assertAlmostEqual(f["absorbed"], q2.fractions()["absorbed"], delta=0.012)
        with self.assertRaises(ValueError):
            t.shoot(Beam(0.4, 1.0), 32, branches=(0.3, 0.2))

    def test_changing_the_z_majorant_does_not_turn_off_absorption(self):
        labels = np.zeros((8, 8, 8), np.uint16)
        labels[4:] = 1
        t = Transport(
            labels,
            0.025,
            [Optical(100, 0, 0.2), Optical(10, 0, 0)],
            index=1.0,
            device="cpu",
        )
        result = t.shoot(Beam(0.1, 1), 65536)
        self.assertAlmostEqual(
            result.fractions()["transmitted"], math.exp(-1.1), delta=0.006
        )

    def test_virtual_detector_can_skip_heating_voxels_without_losing_photons(self):
        t = Patch(
            (0.32, 0.32),
            vessels=(Vessel(((0.0, -0.15, 0.20), (0.0, 0.15, 0.20)), 0.10),),
        ).medium(595, device="cpu")
        beam = Beam(0.2, 1.0)
        args = dict(flood=True, rays=8192)
        full = t.shoot(beam, **args)
        light = t.shoot(beam, **args, surface_only=True)
        self.assertEqual(light.quanta.size, 1)
        self.assertIsNone(light.vessel_j)
        np.testing.assert_array_equal(light.exits, full.exits)
        np.testing.assert_array_equal(light.top_j, full.top_j)
        self.assertEqual(light.fractions(), full.fractions())
        with self.assertRaises(ValueError):
            t.shoot(beam, 64, surface_only=True)

    def test_continuing_long_paths_keeps_all_deposits_and_each_exit(self):
        patch = Patch(
            (0.4, 0.4), vessels=(Vessel(((0.0, -0.19, 0.20), (0.0, 0.19, 0.25)), 0.10),)
        )
        t = patch.medium(595, device="cpu")
        t._minimum_queue = 512
        for kwargs in (
            dict(branches=(0.13, 0.18)),
            dict(flood=True, surface_only=True),
        ):

            def trial(enabled):
                t._compact = enabled
                return t.shoot(Beam(0.2, 1), 16384, seed=469, **kwargs)

            plain = trial(False)
            resumed = trial(True)
            np.testing.assert_array_equal(resumed.quanta.numpy(), plain.quanta.numpy())
            for field in (
                "exits",
                "incident_map_j",
                "top_j",
                "vessel_j",
                "epidermis_j",
            ):
                np.testing.assert_array_equal(
                    getattr(resumed, field), getattr(plain, field)
                )
            self.assertEqual(resumed.fractions(), plain.fractions())

    def test_invalid_medium_does_not_launch(self):
        for row in ((-1, 0, 0.1), (1, 2, 1), (1, 2, -1), (1, math.nan, 0.0)):
            with self.assertRaises(ValueError):
                Optical(*row)
        for data in (
            np.zeros((0, 2, 2), int),
            np.full((1, 1, 1), 2),
            np.full((1, 1, 1), -1),
        ):
            with self.assertRaises(ValueError):
                Transport(data, 0.025, [Optical(2, 1, 0.5)], device="cpu")
        with self.assertRaises(ValueError):
            slab(Optical(0, 10, 0), None, device="cpu")


class Anatomy(TestCase):
    def test_variable_epidermis_and_integrated_melanin(self):
        p = Patch(
            (0.24, 0.16),
            pitch_mm=0.01,
            epidermis_mm=lambda x, y: 0.06 + 0.04 * (x > 0),
            melanin=lambda x, y: 0.04 + 0.12 * (y < 0),
        )
        codes = np.asarray([m.name == "epidermis" for m in p.tags])[p.labels]
        pigment = np.asarray([m.pigment for m in p.tags])[p.labels]
        n = codes.sum(axis=0)
        np.testing.assert_allclose(n * 0.01, p.epidermis_mm)
        self.assertEqual(set(n.ravel()), {6, 10})
        np.testing.assert_allclose(
            pigment.sum(axis=0) / n,
            np.broadcast_to(0.04 + 0.12 * (p.y[:, None] < 0), n.shape),
            atol=6e-5,
        )
        self.assertAlmostEqual(pigment[5, 0, 0], pigment[0, 0, 0] * 3, delta=0.0002)

    def test_custom_named_layer_and_wavelengths(self):
        p = Patch(
            (0.2, 0.2),
            layers=(
                Layer("epidermis", 0.05),
                Layer("dermis", 0.20),
                Layer(
                    "fascia",
                    0.1,
                    lambda nm: Optical(nm / 100.0, 40.0, 0.5),
                    Thermal(0.5, 4.0e6),
                ),
            ),
        )
        self.assertEqual(p.tags[2].name, "fascia")
        self.assertEqual(p.tags[2].at(595).absorption_cm, 5.95)
        for nm in (532, 585, 595, 1064):
            q = p.medium(nm, device="cpu").shoot(Beam(0.15, 2.0), 2048)
            self.assertLess(q.fractions()["error"], 1e-12)
        self.assertEqual(properties("blood", 585).absorption_cm, 191)
        with self.assertRaises(ValueError):
            Layer("extra", 1.0)

    def test_a_branch_has_one_owner(self):
        p = Patch(
            (1.0, 1.0),
            pitch_mm=0.025,
            dz_mm=0.01,
            vessels=(
                Vessel(((0.0, -0.5, 0.3), (0.0, 0.5, 0.3)), 0.2),
                Vessel(((0.0, 0.0, 0.3), (0.18, 0.18, 0.3), (0.42, 0.18, 0.33)), 0.10),
            ),
        )
        self.assertEqual(len(p.segments), 3)
        self.assertGreater(p.length_mm, 1.49)
        center = p.tags[p.labels[30, 20, 20]]
        self.assertEqual(center.name, "blood")
        self.assertLess(center.region, 2)
        ids = p.regions[p.labels]
        self.assertEqual(set(ids[ids >= 0]), {0, 1, 2})
        with self.assertRaises(ValueError):
            Patch(
                (0.4, 0.4),
                vessels=(Vessel(((0.0, 0.0, 0.085), (0.1, 0.0, 0.08)), 0.20),),
            )

    def test_surface_and_segment_outputs_cannot_share_a_name(self):
        path = Vessel(((0.0, 0.0, 0.25), (0.2, 0.0, 0.25)), 0.08)
        for label in ("blood", "wall"):
            with self.assertRaises(ValueError):
                Patch((0.6, 0.4), (Layer("dermis", 0.5), Layer(label, 0.1)), (path,))
        with self.assertRaises(ValueError):
            Patch((0.6, 0.4), (Layer("dermis", 0.5), Layer("epidermis", 0.08)))
        with self.assertRaises(ValueError):
            Patch((0.6, 0.4), (Layer("dermis", 0.4), Layer("dermis", 0.3)))

    def test_identical_anatomy_with_and_without_thermal_aggregation(self):
        p = Patch(
            (0.6, 0.6),
            pitch_mm=0.01,
            vessels=(Vessel(((-0.1, 0.05, 0.21), (0.10, 0.04, 0.24)), 0.10),),
        )
        beam = Beam(0.5, 3.0)
        coarse = p.medium(585, device="cpu", aggregate_xy=4, counts_z=[2] * 100)
        resolved = p.medium(585, device="cpu")
        a = coarse.shoot(beam, 16384)
        b = resolved.shoot(beam, 16384)
        for tag in ("epidermis_j", "vessel_j", "top_j"):
            np.testing.assert_array_equal(getattr(a, tag), getattr(b, tag))
        summed = b.quanta.numpy().reshape(100, 2, 15, 4, 15, 4).sum(axis=(1, 3, 5))
        np.testing.assert_array_equal(summed, a.quanta.numpy().reshape(a.shape))
