"""Recompute the reported checks without running the large GPU scene."""

import json
import math
from pathlib import Path
from unittest import TestCase

import numpy as np

from scripts.research.skin_benchmark import precision
from scripts.research.skin_fixture import tree
from scripts.research.skin_response import Response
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
        for name in ("heat", "benchmark", "view"):
            bills = list(ledgers(record(name)))
            self.assertTrue(bills)
            for bill in bills:
                inside = bill["rise_j"]
                exit_j = sum(bill[k] for k in ("spray_j", "pool_j", "air_j"))
                self.assertAlmostEqual(
                    bill["residual_j"], inside + exit_j - bill["absorbed_j"]
                )
                self.assertLess(bill["relative"], 1e-4)
        b = record("benchmark")["large"]
        self.assertLess(b["max_heat_residual"], 1e-4)
        self.assertLess(b["max_light_residual"], 1e-4)
        second = b["overlap"]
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
        response = np.array(
            [r["wall_over_one"] for r in x["nelson"][0]["trials"] if r["ms"] == 0.45]
        )
        self.assertTrue(np.all(np.diff(response) > 0))
        self.assertGreater(response[-1] - response[0], 0.5)
        y = [r["threshold_j_cm2"] for r in x["kimel"] if r["wavelength_nm"] == 595]
        self.assertEqual(len(y), 3)
        self.assertAlmostEqual(np.mean(y), 6.20, delta=0.01)
        z = x["dierickx"]["by_diameter"]
        self.assertEqual(len(z), 4)
        single = np.mean([r["single_j_cm2"] for r in z])
        total = np.mean([r["combined_j_cm2"] for r in z], axis=0)
        self.assertTrue(np.all(np.diff(total) > 0))
        self.assertAlmostEqual(total[-1] / single, 1.66, delta=0.01)
        self.assertLess(total[-1], 5.5)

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
        trial = record("view")["spray"]
        aligned, shifted = trial["thermal_pair"]
        a, b = trial["bulk_pair"]
        for new, old in [(aligned, a), (shifted, b)]:
            for key in ("absorbed_j", "peak_c", "min_c", "uncovered"):
                self.assertEqual(new[key], old[key])
            self.assertLess(new["max_omega"], old["max_omega"])
            self.assertEqual(new["tiles_over_one"], 0)
        self.assertGreater(shifted["peak_c"], aligned["peak_c"])
        self.assertGreater(shifted["max_omega"], aligned["max_omega"])
        self.assertEqual(a["absorbed_j"], b["absorbed_j"])
        self.assertEqual(a["tiles_over_one"], 0)
        self.assertGreater(b["tiles_over_one"], 0)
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
