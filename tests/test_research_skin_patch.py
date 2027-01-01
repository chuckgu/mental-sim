"""CPU checks of exposure kinetics and nonperturbing spatial readouts."""

from pathlib import Path
import json
import math
from unittest import TestCase

import numpy as np

from drillbench.skin import Beam, Laser, Layer, Optical, Patch, Vessel
from drillbench.skin.heat import Heat, Mesh, INSULATED
from drillbench.skin.materials import SKIN, WALL, THERMAL
from drillbench.skin.photons import Transport, entry
from drillbench.studio.thermometry import R_GAS, A, ACTIVATION
from scripts.research.skin_shock import isothermal


def evidence(name):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks" / f"skin-{name}.json"
        ).read_text()
    )


def tube(x=0.0, diameter=0.2, wall=0.01):
    return Patch(
        (0.60, 1.0),
        (Layer("dermis", 0.6),),
        (Vessel(((x, -0.50, 0.30), (x, 0.50, 0.30)), diameter, wall),),
        pitch_mm=0.02,
        dz_mm=0.01,
    )


class ShortExposure(TestCase):
    def test_constant_exposure_matches_two_limiting_rates(self):
        self.assertIs(THERMAL["epidermis"].kinetics, SKIN)
        self.assertIs(THERMAL["dermis"].kinetics, SKIN)
        self.assertIs(THERMAL["wall"].kinetics, WALL)
        for t in [33, 62, 82, 98, 134]:
            rt = R_GAS * (t + 273.15)
            long = 4.7e89 * math.exp(-567000 / rt)
            short = 1.45e4 * math.exp(-10300 / rt)
            k = (long**-0.161 + short**-0.161) ** (-1 / 0.161)
            self.assertAlmostEqual(float(SKIN.rate(t)) / k, 1.0, places=11)
            h = Heat(
                Mesh.uniform(THERMAL["dermis"], (1, 1, 1), 0.1),
                device="cpu",
                initial_c=t,
            )
            h.advance(0.001, bath=INSULATED)
            np.testing.assert_allclose(
                h.state().ravel()[2:],
                [k * 0.001, A * math.exp(-ACTIVATION / rt) * 0.001],
                rtol=4e-5,
            )

    def test_iso_and_reconstructed_profile_are_distinct(self):
        s = evidence("shock")
        for point, target in zip(s["isothermal"], [134, 98, 82, 73, 62], strict=True):
            t = isothermal(SKIN, point["ms"] * 0.001)
            self.assertAlmostEqual(t, point["vhs_c"])
            self.assertAlmostEqual(t, target, delta=0.5)
        self.assertLess(s["isothermal"][-1]["printed_c"], -100)
        self.assertAlmostEqual(s["isothermal"][-1]["long_process_c"], 57.13, delta=0.01)
        q = next(v for v in s["shape"] if v["initial_c"] == 20)
        self.assertLess(q["at_laser_stop"], 0.25)
        self.assertAlmostEqual(q["omega"], 1.016, delta=0.003)
        self.assertNotAlmostEqual(q["omega"], q["stacked_estimate"], places=1)

    def test_epidermal_volume_threshold_is_not_the_first_cell(self):
        q = evidence("epidermis")["norvang"]
        self.assertEqual(len(q), 16)
        for r in q:
            self.assertGreater(r["half_thickness_j_cm2"], r["omega_one_j_cm2"])
            self.assertGreater(r["omega_one_j_cm2"], r["bulk_first_j_cm2"])


class SpatialReadout(TestCase):
    def test_front_is_superficial_and_axis_reversal_changes_handedness_only(self):
        p = tube()
        for order in [1, -1]:
            if order < 0:
                v = p.vessels[0]
                p = Patch(
                    (0.60, 1),
                    p.layers,
                    (Vessel(v.points_mm[::-1], 0.2),),
                    pitch_mm=0.02,
                    dz_mm=0.01,
                )
            i, _, j = np.unravel_index(p.wall_index, p.labels.shape)
            phi = np.arctan2(-order * p.x[j], 0.3 - p.z[i])
            np.testing.assert_array_equal(
                p.wall_bin % 8, np.floor(phi * 4 / math.pi + 0.5).astype(int) % 8
            )
            laser = Laser(p, device="cpu", resolution=None)
            history = laser.heat.state()
            history[..., -1] = (p.z[:, None, None] < 0.30).astype(float)
            laser.heat.history.assign(history.reshape(-1, 4))
            wall = laser.damage()["wall"]
            s = wall.sectors
            np.testing.assert_equal(s.fraction_over_one[:, 0], 1.0)
            np.testing.assert_equal(s.fraction_over_one[:, 4], 0.0)
            np.testing.assert_allclose(wall.fraction_over_one, 0.5)
            np.testing.assert_allclose(s.volume_mm3.sum(axis=1), wall.volume_mm3)

    def test_empty_wedges_are_distinct_from_intact_wall(self):
        p = tube(0.01, 0.1)
        s = Laser(p, device="cpu").damage()["wall"].sectors
        self.assertTrue(np.all(s.cells[:, [2, 6]] == 0))
        np.testing.assert_array_equal(np.isnan(s.fraction_over_one), s.cells == 0)
        self.assertTrue(np.all(s.fraction_over_one[s.cells > 0] == 0))
        self.assertEqual(s.cells.sum(), len(p.wall_index))
        expected = math.pi * (0.1 + 0.01) * 0.01
        self.assertAlmostEqual(s.volume_mm3.sum() / expected - 1, -0.4212547524)
        empty = Laser(tube(wall=0), device="cpu").damage()["wall"].sectors
        self.assertTrue(np.isnan(empty.fraction_over_one).all())

    def test_pending_parent_exposure_is_counted_once(self):
        q = Laser(tube(diameter=0.25), device="cpu")
        self.assertIsNotNone(q.nest)
        for heat in [q.nest.fine, q.heat]:
            history = heat.state()
            history[..., -1] = 0.5
            heat.history.assign(history.reshape(-1, 4))
        q._dirty = True
        seen = q.damage()["wall"]
        np.testing.assert_equal(seen.fraction_over_one, 1.0)
        np.testing.assert_equal(seen.sectors.fraction_over_one, 1.0)
        q._resolve()
        np.testing.assert_equal(q.damage()["wall"].sectors.fraction_over_one, 1.0)
        np.testing.assert_equal(q.damage()["wall"].max_omega, 1.0)

    def test_ir_averages_depth_and_partial_pixels(self):
        p = Patch((0.24, 0.12), (Layer("dermis", 0.1),), pitch_mm=0.03, dz_mm=0.01)
        q = Laser(p, device="cpu", resolution=None)
        t = np.full(p.labels.shape, 33.0)
        t[0, :, :3] = 53
        t[1, :, 3] = 43
        q.heat.start(t)
        for u in [10, 15, 20]:
            image = q.surface_c(u)
            w = np.exp(-np.arange(10) * 10 / u)
            a, b = (w / w.sum())[:2] * [20, 10]
            expected = np.broadcast_to([0.9 * a + 0.10 * b, 0.20 * b, 0], (2, 3))
            np.testing.assert_allclose(image, 33 + expected, atol=1e-5)
        with self.assertRaises(ValueError):
            q.surface_c(0)

    def test_observing_both_meshes_changes_no_bits(self):
        def run(read):
            q = Laser(tube(), device="cpu", rays=2048)
            for delay in (0.001, 0.04):
                q.fire(Beam(0.40, 2.0), 0.45)
                q.wait(delay)
                if read:
                    q.surface_c()
                    q.damage()
            shot = q.fire(Beam(0.4, 1.0, (0.25, 0)), 0.45)
            return (
                shot.light.dose_j,
                q.nest.fine.state(),
                q.heat.state(),
                q.heat.temperatures(),
                q.damage()["wall"].sectors.fraction_over_one,
            )

        for a, b in zip(run(False), run(True), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_raw_network_and_cylinders_include_all_directions(self):
        d = evidence("wall")
        q = d["tree"]
        n = np.asarray(q["cells"])
        m = np.asarray(q["over_one"])
        self.assertEqual(n.shape, (96, 8))
        self.assertTrue(np.all((0 <= m) & (m <= n)))
        self.assertEqual(int((n == 0).sum()), q["empty"])
        np.testing.assert_allclose(m.sum(0) / n.sum(0), q["direction_fraction"])
        for row in d["cylinders"]:
            exact = math.pi * d["wall_um"] * (row["diameter_um"] + d["wall_um"]) * 1e-6
            self.assertAlmostEqual(exact, row["exact_mm3"])
            measured = (
                2 * sum(row["cells"]) * row["pitch_um"] ** 2 * row["dz_um"] * 1e-9
            )
            self.assertAlmostEqual(measured, row["voxel_mm3"])


class SideBoundary(TestCase):
    def test_off_patch_beam_is_not_folded_back_to_the_sample(self):
        q = Laser(tube(), device="cpu", rays=4096)
        a = q.fire(Beam(0.8, 2.0, (2, 2), 35), 1.0).light
        self.assertEqual(a.outside_j, a.incident_j)
        self.assertEqual(a.absorbed_j, 0)
        self.assertEqual(a.top_j.sum(), 0)
        self.assertEqual(a.fractions()["error"], 0)
        self.assertEqual(q.balance()["absorbed_j"], 0)

    def test_primary_clipping_precedes_interface_and_splitting(self):
        t = Transport(
            np.zeros((3, 8, 8), np.uint16), 0.05, [Optical(15, 120, 0.5)], device="cpu"
        )
        b = Beam(0.3, 1.0, (0.2, 0.2), 25.0, 0)
        both = [
            t.shoot(b, 32768, sides=mode, branches=(0.16, 0.21))
            for mode in ("open", "mirror")
        ]
        for f in both:
            self.assertAlmostEqual(f.outside_j / f.incident_j, 0.75, delta=0.01)
            on = f.incident_j - f.outside_j
            self.assertAlmostEqual(f.incident_map_j.sum(), on)
            self.assertAlmostEqual(f.specular_j, on * entry(b, t.index)[0])
            self.assertAlmostEqual(f.fractions()["error"], 0)
        np.testing.assert_array_equal(both[0].outside_rays, both[1].outside_rays)
        self.assertGreater(both[0].fractions()["side"], 0)
        self.assertEqual(both[1].fractions()["side"], 0)
        self.assertGreater(both[1].absorbed_j, both[0].absorbed_j)

    def test_boundary_choice_uses_raw_perimeter_energies(self):
        d = evidence("edges")
        for mode in ("open", "mirror"):
            q = np.array(
                [
                    [x[tag]["perimeter_j"] for tag in ("reference", mode)]
                    for x in d["cases"]
                    if x["center_x_mm"]
                ]
            )
            self.assertEqual(q.shape, (4, 2, 60))
            loss = abs(q[:, 1] - q[:, 0]).sum() / q[:, 0].sum()
            self.assertAlmostEqual(loss, d["pooled_perimeter_l1"][mode])
        self.assertEqual(
            d["closer"], min(d["pooled_perimeter_l1"], key=d["pooled_perimeter_l1"].get)
        )
        self.assertEqual(d["closer"], Laser(tube(), device="cpu").sides)
