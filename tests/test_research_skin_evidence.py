"""Recompute the reported checks without running the large GPU scene."""

import json
import math
from pathlib import Path
from unittest import TestCase

import numpy as np

from scripts.research.skin_benchmark import precision
from scripts.research.skin_fixture import tree
from scripts.research.skin_response import Response
from drillbench.skin.heat import LATENT_J_KG
from drillbench.skin.materials import WALL


ROOT = Path(__file__).resolve().parents[1]


def record(name):
    return json.loads((ROOT / "benchmarks" / f"skin-{name}.json").read_text())


def ledgers(x):
    if isinstance(x, dict):
        if "residual_j" in x:
            yield x
        for value in x.values():
            yield from ledgers(value)
    elif isinstance(x, list):
        for value in x:
            yield from ledgers(value)


class Evidence(TestCase):
    def test_van_de_hulst_and_giovanelli_total_not_diffuse(self):
        t = record("transport")
        giov = t["semi_infinite"]
        for name, x, target, se in (
            ("van_de_hulst_R", t["thin"]["diffuse"], 0.09739, t["thin"]["diffuse_se"]),
            (
                "van_de_hulst_T",
                t["thin"]["transmitted"],
                0.66096,
                t["thin"]["transmitted_se"],
            ),
            (
                "giovanelli_total",
                giov["specular"] + giov["diffuse"],
                0.2600,
                giov["diffuse_se"],
            ),
        ):
            z = (x - target) / se
            self.assertAlmostEqual(t["checks"][name]["z"], z)
            self.assertLess(abs(z), 3)
        self.assertAlmostEqual(giov["specular"], 0.04)
        self.assertGreater(abs(giov["diffuse"] - 0.26), 3 * giov["diffuse_se"])

    def test_prepare_does_not_overwrite_a_reference_program(self):
        from tempfile import TemporaryDirectory
        from scripts.research.skin_transport import prepare

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            example = folder / "layers.mci"
            example.write_text("unchanged")
            with self.assertRaises(FileExistsError):
                prepare(folder)
            self.assertEqual(example.read_text(), "unchanged")

    def test_depth_error_sums_discrepancies_before_normalizing(self):
        for name in ("mcml", "mcxyz"):
            m = record("transport")[name]
            a, b = (np.array(m[k]) for k in ("external_bins", "bins"))
            self.assertEqual(len(a), 16)
            self.assertGreater(m["external_rays"], 1_000_000)
            self.assertAlmostEqual(a.sum(), sum(m["external_tissue"]))
            self.assertAlmostEqual(b.sum(), sum(m["tissue"]))
            self.assertAlmostEqual(b.sum(), m["balance"]["absorbed"])
            self.assertAlmostEqual(abs(b - a).sum() / a.sum(), m["relative_l1"])
            self.assertLess(m["relative_l1"], 0.01)

    def test_cumulative_thermal_energy_including_cooling(self):
        for name in ("heat", "benchmark", "view", "wall", "phase"):
            bills = list(ledgers(record(name)))
            self.assertTrue(bills)
            for bill in bills:
                inside = bill["rise_j"] + bill.get("latent_j", 0.0)
                exit_j = sum(bill[k] for k in ("spray_j", "pool_j", "air_j"))
                self.assertAlmostEqual(
                    bill["residual_j"], inside + exit_j - bill["absorbed_j"]
                )
                self.assertLess(bill["relative"], 1e-4)
        b = record("benchmark")["large"]
        self.assertLess(b["max_heat_residual"], 1e-4)
        self.assertLess(b["max_light_residual"], 1e-4)
        second = b["overlap"]
        for q in (b["example"], b["first"], *b["contrasts"].values(), second):
            self.assertGreater(q["optical_extension_j"], 0)
            self.assertAlmostEqual(
                q["to_heat_j"] + q["optical_extension_j"],
                q["incident_j"] * q["optical"]["absorbed"],
            )
        self.assertAlmostEqual(
            second["heat"]["absorbed_j"], b["nine_second_wait"]["heat"]["absorbed_j"]
        )
        self.assertGreater(
            second["heat"]["absorbed_j"], b["first"]["heat"]["absorbed_j"]
        )
        self.assertAlmostEqual(second["elapsed_s"], 2.1)

    def test_precision_is_for_one_shot_even_outside_the_spot(self):
        q = precision([[[3, 8]], [[5, 10]], [[4, 9]]])
        self.assertAlmostEqual(q["cv"]["maximum"], 0.25)
        with self.assertRaises(ValueError):
            precision([[[0, 4]], [[0, 5]]])
        b = record("benchmark")["large"]
        paths = tree()
        self.assertGreaterEqual(sum(v.length_mm for v in paths), 40.0)
        self.assertAlmostEqual(
            b["settings"]["network_mm"], sum(v.length_mm for v in paths)
        )
        self.assertTrue(
            all(
                0.1 <= v.diameter_mm <= 0.4
                and all(0.2 <= p[2] <= 0.5 for p in v.points_mm)
                for v in paths
            )
        )
        n_segments = sum(round(2 * v.length_mm) for v in paths)
        self.assertEqual(b["resamples"], len(b["each_s"]))
        self.assertAlmostEqual(b["seconds"]["mean"], np.mean(b["each_s"]), places=6)
        read = b["each_including_read_s"]
        self.assertAlmostEqual(b["including_read_s"]["mean"], np.mean(read), places=6)
        self.assertTrue(np.all(np.asarray(read) >= b["each_s"]))
        ordering = record("benchmark")["controls"]["scheduling"]
        self.assertEqual(ordering["photons"], b["settings"]["rays"])
        self.assertGreater(ordering["packets"], ordering["photons"])
        self.assertTrue(ordering["bitwise_equal"])
        self.assertGreater(ordering["common_fraction"], 0)
        self.assertLess(ordering["common_fraction"], 1)
        for stencil in ("stencil_reference", "stencil_cached"):
            self.assertGreater(ordering[stencil]["emission_s"], 0)
            self.assertGreater(ordering[stencil]["cooling_s"], 0)
        for name, shape in [("vessels", (n_segments,)), ("epidermis", (16, 16))]:
            item = b[name]
            cv = np.array(item["by_region"])
            self.assertEqual(cv.shape, shape)
            self.assertAlmostEqual(cv.max(), item["cv"]["maximum"], places=6)
            self.assertEqual(cv.max(), cv[tuple(item["worst"])])
            self.assertGreater(item["weakest_j"], 0)
            self.assertEqual((cv > 0.02).sum(), item["above_two_percent"])
            self.assertLessEqual(cv.max(), 0.02)

    def test_nested_thermal_solver_keeps_resolved_absorption(self):
        b = record("benchmark")
        for ms in (1.5, 6):
            q = {item["mesh"]: item for item in b["small"]["cases"] if item["ms"] == ms}
            self.assertEqual(q["nested"]["max_energy_diff_j"], 0)

            def wall(name):
                return q[name]["regions"]["wall"]["peak_c"]

            self.assertLess(abs(wall("nested") - wall("uniform")), 0.02)
            self.assertGreater(abs(wall("merged") - wall("uniform")), 5)
            self.assertLess(q["task_pitch"]["heat"]["relative"], 1e-4)
        ctrl = b["controls"]
        for name in ("original", "tick", "dense"):
            self.assertAlmostEqual(ctrl[name]["elapsed_s"], 1.05)
        self.assertEqual(ctrl["original"]["optical"], ctrl["tick"]["optical"])
        self.assertEqual(ctrl["dense"]["rays"], 16 * ctrl["original"]["rays"])
        self.assertGreater(ctrl["original"]["regions"]["blood"]["at_boiling"], 0.0)

    def test_small_spot_grid_check_also_crosses_the_damage_threshold(self):
        b = record("benchmark")["transition"]
        self.assertEqual((b["diameter_mm"], b["fluence_j_cm2"]), (1.0, 15.0))
        for ms in (1.5, 6):
            rows = {x["mesh"]: x for x in b["cases"] if x["ms"] == ms}
            counts = {}
            for name, x in rows.items():
                self.assertEqual(x["wall_valid_sites"], 320)
                self.assertAlmostEqual(
                    x["wall_samples"], x["wall_hit_sites"] / x["wall_valid_sites"]
                )
                self.assertGreater(x["wall_samples"], 0)
                self.assertLess(x["wall_samples"], 1)
                self.assertLess(x["heat"]["relative"], 1e-4)
                counts[name] = x["wall_hit_sites"]
            self.assertEqual(rows["nested"]["max_energy_diff_j"], 0)
            self.assertEqual(counts["uniform"], counts["nested"])
            self.assertGreater(counts["task_pitch"], counts["uniform"])
            self.assertGreater(counts["merged"], counts["task_pitch"])

    def test_threshold_uses_integral_of_rate_not_averaged_temperature(self):
        dt = np.array([0.1, 0.1])
        r = Response(33.0, np.array([[0.0, 10.0], [50.0, 10.0]]), dt, WALL)
        f = r.threshold()
        self.assertGreaterEqual(r.omega(f).max(), 1.0)
        self.assertLess(r.omega(f - 0.00001).max(), 1.0)
        self.assertEqual(np.argmax(r.omega(f)), 0)

    def test_wavelength_and_delay_contrasts_do_not_hide_failed_predictions(self):
        x = record("vessels")
        for row in x["shadow"]:
            if "exact" in row:
                self.assertAlmostEqual(
                    row["transmission"],
                    math.exp(-191 * row["diameter_um"] / 1e4),
                    delta=0.002,
                )
        small = [r for r in x["nelson"][0]["trials"] if r["ms"] == 0.45]
        self.assertEqual([r["fluence"] for r in small], [3, 4, 5, 6])
        self.assertTrue(all(r["wall_over_one"] == 0 for r in small))
        self.assertTrue(np.all(np.diff([r["boiled_fraction"] for r in small]) > 0))
        y = [r["threshold_j_cm2"] for r in x["kimel"] if r["wavelength_nm"] == 595]
        self.assertEqual(len(y), 3)
        self.assertAlmostEqual(np.mean(y), 6.74, delta=0.01)
        z = x["dierickx"]["by_diameter"]
        self.assertEqual(len(z), 4)
        single = np.mean([r["single_j_cm2"] for r in z])
        total = np.mean([r["combined_j_cm2"] for r in z], axis=0)
        self.assertTrue(np.all(np.diff(total) > 0))
        self.assertAlmostEqual(total[-1] / single, 1.66, delta=0.01)
        self.assertLess(total[-1], 5.5)

    def test_initial_fixed_blood_and_no_latent_heat_comparison_is_preserved(self):
        x = record("vessels-initial")
        response = np.array(
            [r["wall_over_one"] for r in x["nelson"][0]["trials"] if r["ms"] == 0.45]
        )
        self.assertTrue(np.all(np.diff(response) > 0))
        self.assertGreater(response[-1] - response[0], 0.5)
        y = [r["threshold_j_cm2"] for r in x["kimel"] if r["wavelength_nm"] == 595]
        self.assertEqual(len(y), 3)
        self.assertAlmostEqual(np.mean(y), 6.20, delta=0.01)

    def test_absorbing_column_and_binned_spectra_are_not_patient_fits(self):
        samples = record("epidermis")
        q = samples["norvang"]
        for group, mu in [("covered", 360), ("exposed", 770)]:
            data = [x for x in q if x["group"] == group]
            self.assertEqual({x["coefficient_m"] for x in data}, {mu})
            column = [x["epidermis_mm"] * x["fraction"] for x in data]
            np.testing.assert_allclose(column, column[0], atol=1e-8)
        groups = record("spectrum-initial")["groups"]
        self.assertEqual([m["spectra"] for m in groups], [1193, 1068, 250])
        self.assertTrue(all(m["largest_error_nm"] == 694 for m in groups))
        self.assertGreater(groups[1]["mean_abs_error"], 0.13)

    def test_direct_phase_calculation_keeps_the_same_epidermal_comparisons(self):
        trial = record("epidermis")
        ruby, dye = trial["norvang"], trial["dye_laser"]
        self.assertEqual((len(ruby), len(dye)), (16, 33))
        for row in ruby + dye:
            wet = row["with_phase"]
            self.assertEqual(wet["boiling_c"], 100)
            self.assertLess(wet["heat_error"], 1e-4)
            self.assertGreaterEqual(wet["half_thickness_j_cm2"], wet["omega_one_j_cm2"])
        for key in ("omega_one_j_cm2", "half_thickness_j_cm2"):
            self.assertLess(
                max(abs(row["with_phase"][key] - row[key]) for row in ruby), 0.025
            )
            covered = [
                row["with_phase"][key] for row in ruby if row["group"] == "covered"
            ]
            exposed = [
                row["with_phase"][key] for row in ruby if row["group"] == "exposed"
            ]
            self.assertLess(max(covered), 23)
            self.assertLess(min(exposed), 8)
            self.assertGreater(max(exposed), 8)

    def test_preview_compares_same_photon_budget_at_the_first_tick(self):
        from PIL import Image

        n = record("view")["network"]
        self.assertEqual(n["pre"]["clock_s"], 0.0)
        self.assertAlmostEqual(n["post"]["clock_s"], 0.1)
        for item in (n["pre"], n["post"]):
            self.assertLessEqual(max(item["pixel_mm"]), 0.05)
            self.assertLess(item["maximum_residual"], 1e-4)
            quick = item["preview_rays"] * len(item["preview_bands"])
            broad = item["broad_rays"] * len(n["nm"])
            self.assertTrue(0 <= quick - broad < 32 * len(n["nm"]))
        self.assertNotEqual(n["pre"]["independent_seed"], n["post"]["independent_seed"])
        for row in n["rgb_mae"]:
            self.assertGreater(row["change_independent"], row["change_preview"])
        rows = n["rgb_mae"]
        self.assertEqual([r["pixel_mm"] for r in rows], [0.05, 0.1, 0.2, 0.4])
        self.assertLess(
            rows[0]["change_preview"], rows[0]["change_without_shared_bounds"]
        )
        for row in rows:
            self.assertLessEqual(
                row["post_preview"], row["post_bands_only"] + row["post_fewer_photons"]
            )
        self.assertGreater(rows[0]["post_preview"], rows[0]["mean_abs_change"])
        for name, shape in [("skin-light", (729, 360)), ("skin-network", (1286, 640))]:
            with Image.open(
                ROOT / "docs" / "product" / "research" / "images" / f"{name}.png"
            ) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, shape)
                image.verify()

    def test_equal_optical_input_when_only_coolant_position_changes(self):
        for source in ("view-initial", "view"):
            trial = record(source)["spray"]
            single_voxel = (
                "tiles_over_one" if source == "view-initial" else "tiles_any_voxel"
            )
            aligned, shifted = trial["thermal_pair"]
            a, b = trial["bulk_pair"]
            for new, old in [(aligned, a), (shifted, b)]:
                for key in ("absorbed_j", "peak_c", "min_c", "uncovered"):
                    self.assertEqual(new[key], old[key])
                self.assertLess(new["max_omega"], old["max_omega"])
                if source == "view-initial":
                    # The earlier, dimmer optical source did not reach
                    # the old single-voxel threshold even off axis.
                    self.assertEqual(new["tiles_over_one"], 0)
                else:
                    self.assertEqual(new["tiles_over_half"], 0)
                    self.assertEqual(old["tiles_over_half"], 0)
                    self.assertLess(new["relative"], 1e-4)
            self.assertEqual(aligned[single_voxel], 0)
            if source == "view":
                self.assertEqual(shifted[single_voxel], 5)
                self.assertEqual(b[single_voxel], 31)
                self.assertGreater(shifted["fraction_over_one"], 0)
            self.assertGreater(shifted["peak_c"], aligned["peak_c"])
            self.assertGreater(shifted["max_omega"], aligned["max_omega"])
            self.assertEqual(a["absorbed_j"], b["absorbed_j"])
            self.assertEqual(a[single_voxel], 0)
            self.assertGreater(b[single_voxel], 0)
            self.assertGreater(b["fraction_over_one"], a["fraction_over_one"])
        pair = record("view")["pair"]
        self.assertLessEqual(max(pair["pixel_mm"]), 0.05)
        self.assertGreater(
            pair["pre"]["near"]["contrast_550"], pair["pre"]["deep"]["contrast_550"]
        )
        self.assertLess(pair["post"]["spot"]["spread"], pair["pre"]["spot"]["spread"])
        ctrl = pair["fixed_optics"]
        before = pair["pre"]["near"]["rgb"][0]
        self.assertLess(pair["post"]["near"]["rgb"][0], before - 5)
        self.assertAlmostEqual(ctrl["vessel"]["near"]["rgb"][0], before, delta=1)
        self.assertAlmostEqual(
            ctrl["spot"]["spot"]["spread"], pair["pre"]["spot"]["spread"], delta=2
        )

    def test_steam_snapshots_include_every_segment_and_conserve_mass(self):
        raw = record("phase")
        self.assertEqual(raw["latent_j_kg"], LATENT_J_KG)
        for item in raw["uniform"]:
            dt = item["dt_s"]
            self.assertAlmostEqual(
                item["duration_s"], LATENT_J_KG * raw["water_kg_m3"]["blood"] / 1e11
            )
            self.assertLess(abs(item["plateau_samples"] * dt - item["duration_s"]), dt)
        network = raw["network"]
        self.assertEqual(
            [s["boiling_c"] for s in network["trials"]], [None, 100.0, 120.0, 140.0]
        )
        for item in network["trials"]:
            self.assertEqual(item["light"], network["trials"][0]["light"])
            self.assertLess(item["light"]["error"], 1e-12)
            last = np.zeros(96)
            for point in item["samples"]:
                segments = point["by_segment"]
                fraction = np.array(segments["fraction_reached"])
                self.assertEqual(fraction.shape, (96,))
                self.assertTrue(np.all((fraction >= last) & (fraction <= 1.0)))
                last = fraction
                self.assertAlmostEqual(
                    np.average(fraction, weights=segments["volume_mm3"]),
                    point["fraction_reached"],
                )
                self.assertAlmostEqual(
                    sum(segments["vapor_mg"]), point["blood_vapor_mg"]
                )
                self.assertTrue(
                    np.all(
                        np.array(segments["cell_peak_sum_mg"]) >= segments["vapor_mg"]
                    )
                )
                self.assertAlmostEqual(
                    point["latent_from_regions_j"],
                    point["budget"]["latent_j"],
                    delta=1e-8,
                )
                self.assertLessEqual(
                    point["blood_vapor_mg"] * 1e-6 * LATENT_J_KG,
                    point["budget"]["latent_j"] + 1e-8,
                )
                if item["boiling_c"] and point["fraction_dried"] == 0.0:
                    self.assertLessEqual(point["peak_c"], item["boiling_c"] + 1e-4)
        before, after, *_ = network["trials"][1]["samples"]
        self.assertGreater(before["blood_vapor_mg"], 0.0)
        self.assertEqual(after["blood_vapor_mg"], 0.0)
        self.assertGreater(after["cell_peak_sum_mg"], 0.0)
        self.assertEqual(after["fraction_reached"], before["fraction_reached"])

    def test_first_vapour_is_bracketed_for_every_lumen_and_wavelength(self):
        raw = record("phase")
        self.assertEqual([q["lumen_um"] for q in raw["dierickx"]], [24, 29, 39, 58])
        self.assertEqual(
            {(q["lumen_um"], q["wavelength_nm"]) for q in raw["kimel"]},
            {(d, w) for d in (100, 200, 337) for w in (585, 595, 600)},
        )
        self.assertEqual(
            {(q["dermal_blood"], q["lumen_um"]) for q in raw["backgrounds"]},
            {(b, d) for b in (0.01, 0.02, 0.05, 0.10) for d in (24, 29, 39, 58)},
        )
        for q in raw["dierickx"] + raw["backgrounds"]:
            self.assertEqual([v["delay_ms"] for v in q["pairs"]], [0.1, 1, 3, 10])
            single = q["thresholds"][0]["linear_j_cm2"]
            last = single
            for v in q["pairs"]:
                self.assertAlmostEqual(v["first_pulse_j_cm2"], 0.8 * single)
                self.assertGreater(v["none_total_j_cm2"], last)
                span = v["first_total_j_cm2"] - v["none_total_j_cm2"]
                self.assertGreater(span, 0.0)
                self.assertLessEqual(span, 0.01)
                self.assertLess(v["maximum_heat_error"], 1e-4)
                last = v["first_total_j_cm2"]
        for q in raw["dierickx"] + raw["backgrounds"] + raw["kimel"]:
            self.assertLess(q["photon_error"], 1e-12)
            self.assertEqual(
                [r["boiling_c"] for r in q["thresholds"]], [100.0, 120.0, 140.0]
            )
            last = 0.0
            for entry in q["thresholds"]:
                self.assertLess(entry["maximum_heat_error"], 1e-4)
                self.assertGreater(entry["fraction_at_first"], 0.0)
                self.assertGreater(entry["none_j_cm2"], last)
                self.assertLessEqual(
                    entry["first_j_cm2"] - entry["none_j_cm2"], 0.01001
                )
                last = entry["first_j_cm2"]

    def test_unchanged_heating_across_void_optics_and_the_first_lstar_crossing(self):
        from scripts.research.skin_whitening import EXPOSURES, brackets

        raw = record("whitening")
        self.assertEqual(raw["threshold_delta_lstar"], 3.0)
        self.assertEqual(
            {(j["group"], j["diameter_mm"]) for j in raw["groups"]},
            {(g, d) for g in ("covered", "exposed") for d in (2, 5)},
        )
        for group in raw["groups"]:
            self.assertEqual(len(group["check"]), 3)
            primary = [group["scan"], *group["check"]]
            self.assertEqual(len({j["pulse_seed"] for j in primary}), 4)
            self.assertEqual(len({j["seed"] for j in primary}), 4)
            scan = group["scan"]
            self.assertEqual(
                [q["fluence_j_cm2"] for q in scan["trials"]], list(EXPOSURES)
            )
            for repeat in group["check"]:
                self.assertEqual(
                    [q["fluence_j_cm2"] for q in repeat["trials"]], brackets(scan)
                )
            for row in primary + group["sensitivity"]:
                crossing = None
                for trial in row["trials"]:
                    diff = trial["post_lstar"] - row["pre_lstar"]
                    self.assertAlmostEqual(trial["change"], diff)
                    if diff >= 3.0 and crossing is None:
                        crossing = trial["fluence_j_cm2"]
                    self.assertLess(trial["optical_error"], 1e-12)
                    self.assertLess(trial["heat_error"], 1e-4)
                self.assertEqual(row["first_j_cm2"], crossing)
            variants = group["sensitivity"]
            self.assertEqual(
                {v["void_fraction"] for v in variants}, {0.0, 0.002, 0.01, 0.05}
            )
            self.assertEqual({v["radius_um"] for v in variants}, {None, 0.25, 0.5, 1.0})
            for name in ("vapor_mg", "boiled_mm3", "dried_mm3", "fluence_j_cm2"):
                self.assertEqual(len({v["trials"][0][name] for v in variants}), 1)

    def test_whitening_depends_on_unknown_void_fraction(self):
        data = record("whitening")
        trigger = data["threshold_delta_lstar"]
        for group in data["groups"]:
            ref = 41 if group["group"] == "covered" else 21
            self.assertIsNone(group["scan"]["first_j_cm2"])
            self.assertTrue(all(t["first_j_cm2"] is None for t in group["check"]))
            series = group["sensitivity"]
            self.assertTrue(all(v["trials"][0]["fluence_j_cm2"] == ref for v in series))
            changes = {
                v["void_fraction"]: v["trials"][0]["change"]
                for v in series
                if v["radius_um"] == 0.5
            }
            self.assertLess(changes[0.01], trigger)
            self.assertGreater(changes[0.05], trigger)
        from PIL import Image

        with Image.open(ROOT / "docs/product/research/images/skin-white.png") as image:
            self.assertEqual(image.size, (646, 320))
            self.assertEqual(image.mode, "RGB")
            image.verify()

    def test_seconds_for_a_warm_overlap_are_separate_from_cold_shots(self):
        raw = record("benchmark")["large"]
        self.assertEqual(raw["settings"]["boiling_c"], 100.0)
        timing = raw["overlap_timings"]
        self.assertEqual(len(timing["seeds"]), 12)
        self.assertEqual(timing["seeds"][-1], raw["overlap"]["seed"])
        for group in (raw, timing):
            self.assertLess(group["max_heat_residual"], 1e-4)
            self.assertLess(group["max_light_residual"], 1e-4)
            for field, values in [
                ("seconds", "each_s"),
                ("including_read_s", "each_including_read_s"),
            ]:
                self.assertAlmostEqual(
                    group[field]["mean"], np.mean(group[values]), delta=1e-6
                )

    def test_the_loaded_and_idle_runs_keep_both_sample_sizes(self):
        record_run = record("timing")
        base = record_run["earlier"]
        for k, n in (("cold", 96), ("overlap", 12)):
            group = base[k]
            self.assertEqual(len(group["each_s"]), n)
            self.assertEqual(len(group["each_including_read_s"]), n)
            self.assertAlmostEqual(np.mean(group["each_s"]), group["seconds"]["mean"])
            self.assertAlmostEqual(
                np.mean(group["each_including_read_s"]),
                group["including_read_s"]["mean"],
            )
        checks = record_run["paired_transport_check"]["runs"]
        for seed in (96000, 96002):
            paired = [r for r in checks if r["seed"] == seed]
            self.assertEqual(len({r["packets"] for r in paired}), 1)
            for mode in ("earlier", "final"):
                self.assertTrue(
                    any(
                        row["collisions_per_launch"]
                        == record_run[mode]["collisions_per_launch"]
                        and row["reads_every"] == record_run[mode]["reads_every"]
                        for row in paired
                    )
                )

    def test_timing_breakdown_keeps_the_unsplit_cooling_history(self):
        b = record("benchmark")
        costs = b["controls"]["components"]
        self.assertEqual([x["initial"]["seed"] for x in costs], [96000, 96001, 96002])
        reference = b["large"]["example"]
        self.assertEqual(costs[0]["initial"]["seed"], reference["seed"])
        for k in ("optical", "heat"):
            self.assertEqual(costs[0]["initial"][k], reference[k])
        for pair in costs:
            for key, elapsed in (("initial", 1.05), ("repeat", 2.1)):
                entry = pair[key]
                self.assertAlmostEqual(entry["elapsed_s"], elapsed)
                parts = [
                    entry[component + "_s"]
                    for component in (
                        "spray",
                        "light",
                        "pulse_heat",
                        "cooling",
                        "readout",
                    )
                ]
                self.assertGreater(min(parts), 0)
                self.assertAlmostEqual(sum(parts), entry["total_s"])
                self.assertLess(entry["heat"]["relative"], 1e-4)
                self.assertLess(entry["optical"]["error"], 1e-4)
                self.assertGreater(entry["packets"], b["large"]["settings"]["rays"])

    def test_preview_time_is_additional_to_transport_and_heat(self):
        photos = record("benchmark")["controls"]["camera"]
        view = record("view")["network"]
        self.assertEqual(len(photos), 2)
        for frame, key in zip(photos, ("pre", "post"), strict=True):
            self.assertEqual(frame["seed"], view[key]["independent_seed"])
            self.assertAlmostEqual(frame["elapsed_s"], view[key]["clock_s"])
            self.assertEqual(frame["rays_per_band"], view[key]["preview_rays"])
            self.assertEqual(frame["nm"], view[key]["preview_bands"])
            self.assertEqual(frame["shape"], [320, 320, 3])
            self.assertGreater(frame["seconds"], 0)
            self.assertLess(frame["residual"], 1e-4)
