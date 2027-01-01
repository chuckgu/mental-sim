"""Independent numerical and API checks for the vascular skin model."""

import json
from pathlib import Path
from unittest import TestCase

import numpy as np
from drillbench.engine import wp
from drillbench.skin import (
    Beam,
    Laser,
    Layer,
    Optical,
    Patch,
    Resolution,
    Spray,
    Vessel,
)
from drillbench.skin.heat import INSULATED
from drillbench.skin.materials import WALL, pigment_cm, properties
from drillbench.skin.photons import Transport, _draw
from scripts.research.skin_benchmark import _temperature
from scripts.research.skin_resolution import bright, surface

wp.set_module_options({"enable_backward": False})
DATA = Path(__file__).resolve().parents[1] / "benchmarks"


def strip(x=0.0, **kw):
    return Patch(
        (0.6, 0.4),
        pitch_mm=0.02,
        dz_mm=0.01,
        vessels=[Vessel(((x, -0.20, 0.30), (x, 0.20, 0.30)), 0.1)],
        **kw,
    )


def laser(**kw):
    return Laser(strip(), rays=8192, device="cpu", **kw)


@wp.kernel
def _advance(
    old: wp.array(dtype=wp.uint32),
    state: wp.array(dtype=wp.uint32),
    value: wp.array(dtype=float),
):
    i = wp.tid()
    old[i] = wp.rand_init(int(old[i]))
    x, y = _draw(state[i])
    state[i] = x
    value[i] = y


class OpticalControls(TestCase):
    def test_known_short_orbits_are_not_states_of_the_new_walk(self):
        periods = [4, 8, 10, 13, 19, 21, 32, 73, 148, 206]
        seed = np.array(
            [
                1223387312,
                751182111,
                95235424,
                847047280,
                81378324,
                80770384,
                35512289,
                31816259,
                18557456,
                37525375,
            ],
            np.uint32,
        )
        old = wp.array(seed, dtype=wp.uint32, device="cpu")
        state = wp.clone(old)
        value = wp.zeros(len(seed), dtype=float, device="cpu")
        previous = [seed]
        current = [seed]
        for _ in range(max(periods)):
            wp.launch(_advance, dim=len(seed), inputs=[old, state, value], device="cpu")
            previous.append(old.numpy().copy())
            current.append(state.numpy().copy())
            self.assertTrue(np.all((value.numpy() >= 0.0) & (value.numpy() < 1.0)))
        for j, n in enumerate(periods):
            loop = np.array(previous)[:n, j]
            self.assertEqual(len(set(loop)), n)
            self.assertEqual(previous[n][j], seed[j])
            self.assertEqual(len(set(np.array(current)[:, j])), max(periods) + 1)
            # Check every point of every loop, not only a single seed.
            x = wp.array(loop.copy(), dtype=wp.uint32, device="cpu")
            v = wp.zeros(n, dtype=float, device="cpu")
            wp.launch(_advance, dim=n, inputs=[wp.clone(x), x, v], device="cpu")
            self.assertTrue(set(x.numpy()).isdisjoint(loop))

    def test_dilution_and_saturation_are_independent(self):
        p = strip()
        self.assertEqual(
            (p.dermal_blood, p.dermal_so2, p.vessel_so2), (0.0131, 0.47, 0.85)
        )
        a = strip(dermal_blood=0.05, dermal_so2=0.91)
        b = strip(vessel_so2=0.64)

        def tag(p, name):
            return next(t.at(595) for t in p.tags if t.name == name)

        self.assertNotEqual(tag(p, "dermis"), tag(a, "dermis"))
        self.assertEqual(tag(p, "blood"), tag(a, "blood"))
        self.assertNotEqual(tag(p, "blood"), tag(b, "blood"))
        self.assertEqual(tag(p, "dermis"), tag(b, "dermis"))
        self.assertEqual(properties("blood", 585, saturation=0.75).absorption_cm, 191.0)
        self.assertEqual(pigment_cm(585, 3.33), pigment_cm(585, 4))
        for name, scat, power in (
            ("epidermis", 68.7, 1.161),
            ("dermis", 45.3, 1.292),
            ("wall", 45.3, 1.292),
        ):
            for wave in (532, 585, 595, 694, 1064):
                m = properties(name, wave)
                self.assertEqual(m.g, 0.79)
                self.assertAlmostEqual(
                    m.scattering_cm * (1 - m.g), scat * (wave / 500) ** -power
                )
        for k in ("dermal_blood", "dermal_so2", "vessel_so2"):
            with self.assertRaises(ValueError):
                strip(**{k: 1.1})

    def test_optical_bottom_matches_explicit_fat_and_excludes_it_from_heat(self):
        media = [Optical(2, 60, 0.76), Optical(1, 90, 0.81)]

        def shot(n, ext=None):
            layers = np.ones((n, 2, 2), np.uint16)
            layers[:3] = 0
            t = Transport(
                layers,
                (0.25, 0.25, 0.1),
                media,
                index=1.37,
                extension=ext,
                device="cpu",
            )
            return t.shoot(Beam(0.3, 2.0), rays=8192, seed=12, sides="mirror")

        direct = shot(80)
        tail = shot(20, (8.0, 1))
        self.assertGreater(tail.deep_absorbed_j, 0.0)
        np.testing.assert_array_equal(tail.exits, direct.exits)
        np.testing.assert_array_equal(tail.dose_j, direct.dose_j[:20])
        self.assertAlmostEqual(tail.deep_absorbed_j, direct.dose_j[20:].sum())
        self.assertAlmostEqual(tail.absorbed_j, tail.dose_j.sum())
        self.assertLess(tail.fractions()["error"], 1e-12)
        self.assertEqual(strip().extension, (8.0, 2))
        self.assertIsNone(Patch((0.1, 0.1), (Layer("dermis", 0.1),)).extension)

    def test_whole_queue_can_pass_all_split_rings_without_losing_one_quantum(self):
        t = Transport(
            np.zeros((5, 12, 12), np.uint16),
            (0.05,) * 3,
            [Optical(1.0, 2.0, 0.0)],
            device="cpu",
        )
        kwargs = dict(rays=4096, seed=102)
        full = t.shoot(Beam(0.2, 3.0), **kwargs)
        limited = t.shoot(
            Beam(0.2, 3.0), branches=tuple(np.arange(1, 17) * 1e-6), **kwargs
        )
        self.assertEqual(t.split_count, 0)
        self.assertEqual(t.population, [4096] * 17)
        np.testing.assert_array_equal(limited.exits, full.exits)
        np.testing.assert_array_equal(limited.dose_j, full.dose_j)
        self.assertEqual(limited.fractions()["error"], 0.0)

    def test_bright_7mm_beam_16mm_field_with_default_primaries(self):
        # Reproduce the full problem on capable machines. CPU-only hosts
        # recheck its saved output as well as the live queue test above.
        if wp.is_cuda_available():
            q = bright("cuda:0")
        else:
            q = json.loads((DATA / "skin-resolution.json").read_text())["bright"]
        self.assertEqual(q["size_mm"], [16.0, 16.0])
        self.assertEqual(q["diameter_mm"], 7.0)
        self.assertEqual(q["melanin"], 0.02)
        self.assertGreaterEqual(q["network_mm"], 40.0)
        self.assertEqual(max(q["queue"]), 6 << 20)
        self.assertGreater(q["splits"], 0)
        self.assertEqual(q["optical"]["error"], 0.0)
        self.assertLess(q["heat"]["relative"], 1e-4)

    def test_camera_draws_new_seeds_unless_the_caller_pins_one(self):
        r = laser()
        a, b = r.picture(), r.picture()
        self.assertNotEqual(a.seed, b.seed)
        self.assertEqual(a.integrated(2).seed, a.seed)
        self.assertFalse(np.array_equal(a.diffuse, b.diffuse))
        np.testing.assert_array_equal(r.picture(seed=a.seed).diffuse, a.diffuse)
        self.assertEqual(r.time_s, 0.0)
        r.reset()
        self.assertNotEqual(r.picture().seed, a.seed)


class ThermalControls(TestCase):
    def test_all_geometric_directions_use_the_same_uniform_thermal_history(self):
        for dx in (0, 0.01, 0.02, 0.03, 0.04, 0.05):
            q = Laser(strip(x=dx), device="cpu", initial_c=90, air=INSULATED)
            q.wait(0.101)
            probes = q.damage()["wall"].samples
            self.assertEqual(probes.omega.shape, (4, 16))
            np.testing.assert_allclose(probes.arc_mm, [0.05, 0.15, 0.25, 0.35])
            np.testing.assert_allclose(probes.xyz_mm[:, 0, 2], 0.245)
            np.testing.assert_allclose(probes.xyz_mm[:, 8, 2], 0.355)
            np.testing.assert_allclose(probes.omega, 0.101 * WALL.rate(90), rtol=5e-5)
            self.assertTrue((probes.by_direction == 1).all())
            q.reset()
            np.testing.assert_array_equal(q.damage()["wall"].samples.omega, 0)

    def test_no_fictitious_intact_segments_outside_the_volume(self):
        p = Patch(
            (0.4, 0.4),
            pitch_mm=0.02,
            dz_mm=0.01,
            vessels=[Vessel(((-1.0, 0.0, 0.3), (1.0, 0.0, 0.3)), 0.1)],
        )
        r = Laser(p, device="cpu", rays=4096)
        r.fire(Beam(0.2, 0.2), 1.5)
        stats = r.damage()
        for item in ("wall", "blood"):
            m = stats[item]
            self.assertTrue(np.isnan(m.fraction_over_one[[0, 3]]).all())
            self.assertTrue(np.isfinite(m.fraction_over_one[[1, 2]]).all())
            self.assertEqual(m.volume_mm3[0], 0)
            report = _temperature(m)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report["fraction_over_one"], 0)
            self.assertGreater(report["peak_c"], 33)
        s = stats["wall"].samples
        self.assertTrue(np.isnan(s.by_direction[[0, 3]]).all())
        self.assertTrue(np.isnan(s.fraction_over_one[[0, 3]]).all())
        self.assertTrue(np.isfinite(s.fraction_over_one[[1, 2]]).all())

    def test_empty_or_partial_regions_in_benchmark(self):
        from dataclasses import replace

        p = Patch((2.4, 0.4), pitch_mm=0.02, dz_mm=0.01)
        region = Laser(p, device="cpu").damage()["epidermis"]
        empty = replace(region, volume_mm3=np.zeros_like(region.volume_mm3))
        report = _temperature(empty)
        self.assertIsNone(report["fraction_over_one"])
        self.assertIsNone(report["peak_c"])
        self.assertEqual(report["regions_over_half"], 0)
        json.dumps(report, allow_nan=False)

        # Excluding the clipped region still gives a volume-weighted
        # average for unequal segments, with the 50% tie counted.
        r = replace(
            region,
            volume_mm3=np.array([[1, 3, 0]]),
            fraction_over_one=np.array([[0.0, 0.5, np.nan]]),
        )
        self.assertEqual(_temperature(r)["fraction_over_one"], 0.375)
        self.assertEqual(_temperature(r)["regions_over_half"], 1)

    def test_half_cell_interface_and_ir_continue_through_merge(self):
        q = surface("cpu")
        self.assertLess(max(q["max_error_c"]), 1.0)
        for t in (35.0, 55.0):
            i = q["after_ms"].index(t - 0.001)
            self.assertEqual(q["after_ms"][i + 1], t + 0.001)
            pair = np.array(q["interface_and_ir_c"])[i : i + 2]
            self.assertLess(abs(pair[0, 0] - pair[1, 0]), 0.5)

    def test_second_spurt_displaces_only_its_own_footprint(self):
        r = laser()
        b = Beam(0.2, 1.0)
        left = Spray(
            duration_ms=12.0,
            delay_ms=0.0,
            pool_ms=120.0,
            diameter_mm=0.2,
            center_mm=(-0.17, 0),
        )
        right = Spray(
            duration_ms=12.0,
            delay_ms=0.0,
            pool_ms=180.0,
            diameter_mm=0.2,
            center_mm=(0.17, 0),
        )
        r._spray(left, b)
        f = r._pools[0][1].copy()
        r.wait(0.02)
        r._spray(right, b)
        self.assertEqual(len(r._pools), 2)
        np.testing.assert_array_equal(r._pools[1][1], f)
        self.assertTrue((sum(g for _, g, _ in r._pools) <= 1.0).all())
        r.wait(0.095)
        self.assertEqual(len(r._pools), 1)
        np.testing.assert_array_equal(r._pools[0][1], right.coverage(r.heat.mesh, b))
        r._spray(right, b)
        self.assertEqual(len(r._pools), 1)
        r.wait(0.181)
        self.assertFalse(r._pools)
        self.assertLess(r.balance()["relative"], 1.0e-4)


class Sections(TestCase):
    line = ((-0.26, 0.0), (0.26, 0.0))

    def test_overlapping_recordings_neither_change_time_nor_split_the_solve(self):
        def train(take):
            r = laser()
            one = r.fire(Beam(0.4, 1.5), 1.5, section=take)
            r.wait(0.065)
            if take:
                np.testing.assert_array_equal(
                    one.section.times_ms[:4], [0, 1, 1.5, 6.5]
                )
                self.assertFalse(one.section.complete)
                self.assertEqual(one.section.omega.shape[0], len(one.section.times_ms))
            two = r.fire(Beam(0.3, 0.8), 6.0, section=take)
            r.wait(0.10)
            if take:
                for s in (one.section, two.section):
                    self.assertTrue(s.complete)
                    self.assertEqual(s.times_ms[-1], 100.0)
                    self.assertEqual(s.temperature_c.shape, s.omega.shape)
                    self.assertEqual(
                        s.temperature_c.shape[1:], (len(r.patch.z), len(s.xy_mm))
                    )
                    self.assertTrue(np.all(np.diff(s.omega, axis=0) >= -1.0e-7))
                self.assertGreater(two.section.omega[0].max(), 0.0)
                np.testing.assert_array_equal(one.section.temperature_c[0], 33.0)
                np.testing.assert_array_equal(
                    two.section.times_ms[:9], [0, 1, 2, 3, 4, 5, 6, 11, 16]
                )
                self.assertIsNone(r.heat.recorder)
                self.assertIsNone(r._coarse.heat.recorder)
            return (
                r.time_s,
                r.heat.steps,
                r.nest.fine.state(),
                r.heat.temperatures(),
                r.heat.state(),
                two.light.dose_j,
                r.damage()["wall"].samples.omega,
            )

        for a, b in zip(train(self.line), train(None)):
            np.testing.assert_array_equal(a, b)

    def test_sampled_voxel_matches_end_of_step_omega_and_temperature(self):
        p = strip()
        for res in (None, Resolution()):
            r = Laser(p, device="cpu", resolution=res, rays=8192)
            s = r.fire(
                Beam(0.4, 2), 6.0, section=((-0.01, -0.01), (0.21, -0.01))
            ).section
            if r.nest:
                fine = r.nest.fine
                x, y, z = r.nest.window[0]
            else:
                fine = r.heat
                x, y, z = 0, 0, 0
            k = 30
            self.assertAlmostEqual(
                s.temperature_c[-1, k, 0],
                fine.temperatures()[k - z, 9 - y, 14 - x],
                places=4,
            )
            self.assertAlmostEqual(
                s.omega[-1, k, 0],
                fine.state()[k - z, 9 - y, 14 - x, 3],
                delta=max(1e-10, s.omega[-1, k, 0] * 1e-5),
            )
            r.reset()
            r.wait(0.11)
            self.assertFalse(s.complete)

    def test_invalid_section_before_spray(self):
        r = laser()
        for pair in ([(0, 0), (0, 0)], [(0, 0), (1, 1)], [(0, 0), (np.nan, 0)]):
            with self.assertRaises(ValueError):
                r.fire(Beam(0.4, 1), 6, Spray(), section=pair)
        self.assertEqual(r.time_s, 0)


class PublishedControls(TestCase):
    def test_calibration_and_red_capillary_check_are_separate(self):
        from scripts.research.skin_spectrum import lab

        r = json.loads((DATA / "skin-spectrum.json").read_text())
        self.assertEqual(r["selected_exponent"], 4.0)
        self.assertEqual([row["spectra"] for row in r["groups"]], [1193, 1068, 250])
        self.assertEqual(len(r["wavelengths_nm"]), 10)
        self.assertGreater(r["alternative_3_33"][0]["rms"], 0.015)
        for row in r["groups"]:
            self.assertLessEqual(row["rms"], 0.015)
            self.assertEqual(row["dermal_so2"], 0.47)
        self.assertEqual([q["coefficient_m"] for q in r["forearm"]], [360.0, 770.0])
        q = r["vessel"]
        self.assertEqual(
            (q["vessel_so2"], q["depth_mm"], q["diameter_mm"]), (0.85, 0.3, 0.25)
        )
        centre, flank = (
            np.mean([t[k] for t in q["independent"]], axis=0)
            for k in ("centre", "flank")
        )
        np.testing.assert_allclose(lab(centre) - lab(flank), q["delta_lab"])
        _, a, b = q["delta_lab"]
        self.assertGreater(a, 0.0)
        self.assertLessEqual(-b, a / 2)

    def test_both_wall_estimators_vs_unmerged_and_shifted_controls(self):
        r = json.loads((DATA / "skin-resolution.json").read_text())
        self.assertEqual(len(r["schedule"]), 6)
        self.assertEqual(len(r["shifts"]), 6)
        for row in r["schedule"]:
            for k in ("share", "voxel"):
                at, ref, delta = row[k]
                self.assertAlmostEqual(at / ref - 1, delta)
                self.assertLess(abs(delta), 0.02)
        for name in ("shifts", "pitches"):
            for row in r[name]:
                values = list(row["by_fluence"].values())
                self.assertTrue(any(0 < v["share"] < 1 for v in values))
                self.assertLess(max(v["relative"] for v in values), 0.0001)
        data = json.loads((DATA / "skin-wall.json").read_text())["tree"]["geometry"]
        self.assertEqual(data["rings"], 480)
        n = np.array(data["samples"])
        self.assertEqual(n.shape, (96, 16))
        self.assertTrue(np.all(np.array(data["over_one"]) <= n))

    def test_observer_shift_and_revoxelising_a_hot_wall_are_different_controls(self):
        r = json.loads((DATA / "skin-resolution.json").read_text())
        data = r["observer_only"]
        self.assertEqual(data["fluence_j_cm2"], 34)
        ref, *interpolated = data["observations"]
        self.assertEqual((ref["xy_um"], ref["dz_um"]), (5.0, 2.5))
        self.assertEqual(
            {tuple(row["offset_um"]) for row in interpolated},
            {(dx, dz) for dx in (0, 10) for dz in (0, 5)},
        )
        for row in data["observations"]:
            self.assertEqual(len(row["omega"]), 16)
            self.assertGreaterEqual(min(row["omega"]), 1.0)
        self.assertEqual(len(r["fine_shifts"]), 6)
        self.assertEqual(len(r["dense_shifts"]), 6)
        for base, dense in zip(r["shifts"], r["dense_shifts"], strict=True):
            for name in ("dx_mm", "z_mm"):
                self.assertEqual(dense[name], base[name])
            self.assertEqual(dense["rays"], 16 * (1 << 21))
            a, b = base["by_fluence"]["34"], dense["at_34"]
            self.assertEqual(a["complete"], b["complete"])
            self.assertAlmostEqual(a["minimum"], b["minimum"], delta=0.020)
            self.assertLess(b["relative"], 1e-4)
        # Changing the sampled anatomy and solving again still moves
        # the threshold, even with 16 nonempty geometric directions.
        for records in (
            [row["by_fluence"]["34"] for row in r["shifts"]],
            [row["at_34"] for row in r["fine_shifts"]],
        ):
            self.assertEqual({row["minimum"] >= 1.0 for row in records}, {False, True})
            for row in records:
                self.assertEqual(row["complete"] == 16, row["minimum"] >= 1.0)
                self.assertLess(row["relative"], 1e-4)
        for row in r["shifts"]:
            self.assertLess(row["by_fluence"]["30"]["share"], 0.90)
            self.assertGreaterEqual(row["by_fluence"]["34"]["share"], 0.90)
            self.assertEqual(row["by_fluence"]["38"]["complete"], 16)
