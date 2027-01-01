"""Check the frozen 532/755 nm comparisons without repeating large GPU solves."""

from pathlib import Path
import json
from unittest import TestCase
import numpy as np

from scripts.research import skin_closure as study
from scripts.research import skin_radiometry as radiometry
from drillbench.skin import materials
from drillbench.skin.wall import DIRECTIONS, _rings

DATA = Path(__file__).resolve().parents[1] / "benchmarks"


def load_record(name):
    return json.loads((DATA / f"skin-{name}.json").read_text())


class Geometry(TestCase):
    def test_wall_is_inside_the_exposed_window_and_diameter_is_lumen(self):
        for kind, bins in study.BINS.items():
            for low, high, _ in bins:
                mid = (low + high) / 2
                patch = study.window_patch(kind, mid)
                self.assertEqual(patch.layers[0].name, "fat")
                self.assertAlmostEqual(patch.z[-1] + patch.dz / 2, 0.54)
                self.assertAlmostEqual(patch.vessels[0].diameter_mm * 1000, mid)
                ids, _, xyz, ok = _rings(patch)
                self.assertEqual(len(ids), 1)
                self.assertTrue(ok.all())
                distances = np.linalg.norm(xyz[0] - (0, 0, 0.09), axis=1)
                np.testing.assert_allclose(distances, (mid + 10) / 2000)
                self.assertEqual(len(distances), DIRECTIONS)
        with self.assertRaises(ValueError):
            study.window_patch("venule", 125, deep_mm=0.05)

    def test_all_sixteen_directions_must_cross(self):
        def trial(f):
            return {"directions": 16 if f >= 21.762 else 15, "fluence": f}

        lo, hi = study.bracket(trial)
        self.assertLess(lo["fluence"], 21.762)
        self.assertGreaterEqual(hi["fluence"], 21.762)
        self.assertLessEqual(hi["fluence"] - lo["fluence"], 0.01)

    def test_connective_tissue_control_only_changes_thermal_properties(self):
        patch = study.window_patch("venule", 95)
        energy = np.ones(patch.labels.shape)
        control = study.Slice(patch, energy, {}, 33, "cpu")
        primary = study.surroundings(control)
        self.assertIs(primary.joules, energy)
        self.assertEqual(primary.initial_c, control.initial_c)
        self.assertEqual(primary.patch.vessels, patch.vessels)
        np.testing.assert_array_equal(primary.patch.labels, patch.labels)
        self.assertEqual(primary.patch.tags[0].thermal, materials.THERMAL["dermis"])
        self.assertEqual(control.patch.tags[0].thermal, materials.THERMAL["fat"])
        self.assertEqual(primary.patch.tags[1:], control.patch.tags[1:])
        self.assertEqual(primary.patch.tags[0].at(532), patch.tags[0].at(532))

    def test_glass_or_an_undamaged_gap_cannot_add_to_the_clot(self):
        d = study.gel(np.array([0.1, 1, 1.1, 0, 2]), 2.5)
        self.assertEqual(d["intervals"], 2)
        self.assertEqual(d["onset_um"], 2.5)
        self.assertEqual(d["bottom_um"], 12.5)
        self.assertEqual(d["thickness_um"], 7.5)
        untouched = study.gel(np.zeros(4), 2.5)
        self.assertIsNone(untouched["onset_um"])
        self.assertEqual(untouched["thickness_um"], 0)
        self.assertIsNone(untouched["bottom_um"])

    def test_the_glass_trial_keeps_the_reported_spot_sizes(self):
        self.assertEqual(
            [study.oct_spot(d) for d in study.OCT_UM], [5, 5, 5, 4, 3, 3, 3]
        )
        with self.assertRaises(ValueError):
            study.oct_spot(6.2)

    def test_diagnostic_crop_integrates_fractional_pixel_edges(self):
        a = np.zeros((160, 160))
        a[65:95, 62:98] = 1
        self.assertAlmostEqual(radiometry.roi(a), 1.0)
        a[:, 63:97] = 0
        self.assertAlmostEqual(radiometry.roi(a), 1 / 35)
        a[:] = 0
        a[:, 62] = 1
        self.assertAlmostEqual(radiometry.roi(a), 0.5 / 35)

    def test_755_nm_reuses_the_same_blood_and_fat_data(self):
        for so2, absorption in ((1.0, 2.6), (0.0, 8.5)):
            optical = materials.properties("blood", 755, saturation=so2)
            self.assertAlmostEqual(optical.absorption_cm, absorption)
        adipose = materials.properties("fat", 755)
        self.assertAlmostEqual(adipose.absorption_cm, 0.4)
        self.assertAlmostEqual(adipose.scattering_cm * (1 - adipose.g), 14.3)


class HeldOut(TestCase):
    def test_vascular_dose_intervals_and_occurrence_at_ed50_are_distinct(self):
        data = load_record("closure")
        rows = data["hamster"]
        self.assertEqual(data["primary"], "dermal_heat")
        self.assertEqual(len(rows), 6)
        for row in rows:
            a, b = row["bin_um"]
            self.assertIn((a, b, row["observed"]), study.BINS[row["kind"]])
            self.assertEqual(row["lumen_um"], (a + b) / 2)
            self.assertEqual(row["dermal_heat"]["source"], row["fat_heat"]["source"])
            for source in ("dermal_heat", "fat_heat", "suspended", "uniform"):
                sim = row[source]
                self.assertLess(abs(sim["source"]["ledger"]["error"]), 1e-4)
                for key, _ in study.PHASES:
                    detail = sim[key]
                    lo, hi = detail["bracket"]
                    self.assertLessEqual(hi - lo, 0.01)
                    self.assertAlmostEqual(detail["threshold"], (hi + lo) / 2)
                    self.assertLess(detail["below"], 16)
                    self.assertEqual(detail["above"], 16)
                    self.assertEqual(detail["at_ed50"]["fluence"], row["observed"])
                    self.assertEqual(detail["at_threshold"]["fluence"], hi)
                    for item in ("at_ed50", "at_threshold"):
                        sim_item = detail[item]
                        self.assertLess(abs(sim_item["heat_error"]), 1e-4)
                        self.assertEqual(len(sim_item["omega"]), 16)
                        self.assertEqual(
                            sim_item["directions"],
                            sum(x >= 1 for x in sim_item["omega"]),
                        )
                    self.assertGreaterEqual(min(detail["at_threshold"]["omega"]), 1)

    def test_common_solver_control_uses_the_unscaled_photon_field(self):
        rows = load_record("closure")["hamster"]
        gains = [r["uniform"]["source"]["superficial_gain"] for r in rows]
        self.assertGreater(max(gains) - min(gains), 0.5)
        for row in rows:
            control = row["uniform"]
            self.assertEqual(control["initial_c"], 30)
            self.assertAlmostEqual(control["cool_s"] + study.PULSE_S, 0.045)
            self.assertEqual(
                control["source"]["wall_um"], 5 if row["kind"] == "venule" else 10
            )
            self.assertEqual(control["source"]["pitch_um"], 5)

    def test_one_perturbation_at_a_time_and_whole_energy_ledger(self):
        data = load_record("closure")
        controls = data["controls"]
        row = next(
            r
            for r in data["hamster"]
            if r["kind"] == controls["family"] and r["lumen_um"] == controls["lumen_um"]
        )
        primary = row[data["primary"]]
        for key in ("initial_29c", "at_switch_off", "at_45ms", "more_time"):
            self.assertEqual(controls[key]["source"], primary["source"])
        self.assertEqual(controls["initial_29c"]["initial_c"], 29)
        self.assertEqual(
            [
                s["source"]["pitch_um"]
                for s in (controls["coarser"], primary, controls["finer"])
            ],
            [5, 2.5, 1.25],
        )
        self.assertNotEqual(
            controls["other_seed"]["source"]["seed"], primary["source"]["seed"]
        )

        def check(node):
            if isinstance(node, list):
                for item in node:
                    check(item)
            if isinstance(node, dict):
                for key, item in node.items():
                    if key in {"heat_error", "error"}:
                        self.assertLess(abs(item), 1e-4)
                    check(item)

        check(data)

    def test_cuvette_reconstruction(self):
        b = load_record("closure")["blood"]
        self.assertTrue(b["camera"]["source"]["open"])
        self.assertAlmostEqual(
            b["camera"]["source"]["fraction_entered"], 0.98, delta=0.002
        )
        self.assertEqual(b["camera"]["source"]["angle_deg"], 22)
        series = []
        for sample in b["oct"]:
            self.assertFalse(sample["source"]["open"])
            self.assertAlmostEqual(sample["source"]["fraction_entered"], 0.957)
            self.assertLess(abs(sample["source"]["ledger"]["error"]), 1e-4)
            for row in sample["rows"]:
                dose = row["fluence"]
                self.assertEqual(sample["source"]["spot_mm"], study.oct_spot(dose))
                self.assertEqual(study.OCT_UM[dose], row["measured_um"])
                for key, _ in study.PHASES:
                    sol = row[key]
                    self.assertLess(abs(sol["heat_error"]), 1e-4)
                    for label in ("engine", "hemoglobin"):
                        gel = sol[label]
                        if gel["intervals"] == 1:
                            self.assertAlmostEqual(
                                gel["bottom_um"] - gel["onset_um"], gel["thickness_um"]
                            )
                series.append(dose)
        self.assertEqual(series, list(study.OCT_UM))

    def test_two_experiments_prefer_opposite_phase_assumptions(self):
        data = load_record("closure")
        blood = [r for sample in data["blood"]["oct"] for r in sample["rows"]]

        def rmse(delta):
            return np.sqrt(np.mean(np.square(delta)))

        living = []
        cell = []
        for key, _ in study.PHASES:
            living.append(
                rmse(
                    [
                        r[data["primary"]][key]["threshold"] - r["observed"]
                        for r in data["hamster"]
                    ]
                )
            )
            cell.append(
                rmse(
                    [r[key]["engine"]["thickness_um"] - r["measured_um"] for r in blood]
                )
            )
        self.assertEqual([round(float(x), 2) for x in living], [1.90, 5.27])
        self.assertEqual([round(float(x), 2) for x in cell], [57.87, 41.85])

    def test_k_star_scales_half_epidermis_fluence_by_test_pulse_rise(self):
        data = load_record("radiometry")
        self.assertEqual(data["nm"], 755)
        for case in data["cases"]:
            obs = case["diagnostic"]
            self.assertLess(abs(obs["heat_error"]), 1e-4)
            self.assertLess(abs(obs["light_error"]), 1e-4)
            self.assertGreater(obs["rise_c"], 0)
            readings = obs["radiometry"]
            self.assertEqual([s["depth_um"] for s in readings], [15, 1000 / 22])
            self.assertEqual(obs["rise_c"], readings[0]["after_pulse_20ms_c"])
            for sensor in readings:
                self.assertLess(
                    sensor["after_pulse_20ms_c"], sensor["from_onset_20ms_c"]
                )
            self.assertEqual(len(obs["central_fractions"]), 4)
            affected = sum(x >= 0.5 for x in obs["central_fractions"])
            self.assertLessEqual(affected, obs["tiles_over_half"])
            if case["melanin"] == 0.172:
                self.assertEqual(affected, 4)
                self.assertEqual(obs["tiles_over_half"], 52)
            else:
                self.assertEqual(obs["tiles_over_half"], 0)
            self.assertEqual([x["spot_mm"] for x in case["treatment"]], [8, 12])
            for rec in case["treatment"]:
                self.assertLess(abs(rec["light_error"]), 1e-4)
                for trial in rec["trials"]:
                    self.assertLess(abs(trial["heat_error"]), 1e-4)
                    self.assertTrue(all(0 <= x <= 1 for x in trial["fractions"]))
                half = rec["half_epidermis_j_cm2"]
                if half is not None:
                    lo, hi = rec["bracket"]
                    self.assertLessEqual(hi - lo, 0.05)
                    self.assertAlmostEqual(half, (lo + hi) / 2)
                    self.assertAlmostEqual(
                        rec["k_star_c"], obs["rise_c"] * half / data["diagnostic_j_cm2"]
                    )
                    ends = {
                        t["fluence"]: np.median(t["fractions"]) for t in rec["trials"]
                    }
                    self.assertLess(ends[lo], 0.5)
                    self.assertGreaterEqual(ends[hi], 0.5)
                else:
                    self.assertIsNone(rec["k_star_c"])
                    self.assertLess(np.median(rec["trials"][0]["fractions"]), 0.5)
