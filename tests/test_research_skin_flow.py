"""Recount evidence, exercise the thermal path on CPU and audit threshold brackets."""

import csv
from itertools import product
import json
import math
from pathlib import Path
from unittest import TestCase

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from scripts.research import skin_flow as flow
from scripts.research import skin_flow_stats as stats

DATA = Path(__file__).resolve().parents[1] / "benchmarks"


class Evidence(TestCase):
    def test_li_reconstruction_uses_the_exposed_vessels_as_denominator(self):
        # Tables 2 (no arrest) and 4 (arrest followed up at one hour).
        not_stopped = {6: {8: 4, 10: 1}, 20: {8: 2, 12: 1, 14: 1}, 40: {10: 1, 12: 1}}
        stopped = {
            6: {10: 4, 12: 3, 14: 4},
            20: {10: 1, 12: 3, 14: 1},
            40: {10: 1, 12: 1, 15: 3},
        }
        observed = stats.observations()
        for ms in (6, 20, 40):
            rows = observed[str(ms)]["rows"]
            self.assertEqual(
                {r["fluence"]: r["stopped"] for r in rows if r["stopped"]}, stopped[ms]
            )
            self.assertEqual(
                {
                    r["fluence"]: r["exposed"] - r["stopped"]
                    for r in rows
                    if r["stopped"] < r["exposed"]
                },
                not_stopped[ms],
            )
        self.assertEqual(sum(y for v in stopped.values() for y in v.values()), 21)
        self.assertAlmostEqual(observed["6"]["rows"][0]["exact95"][1], 1 - 0.025**0.25)
        self.assertAlmostEqual(observed["6"]["rows"][-1]["exact95"][0], 0.025**0.25)

    def test_li_profile_uses_the_limit_at_the_mixed_dose(self):
        result = stats.profile(stats.LI[6])
        self.assertIsNone(result["slope"])
        self.assertTrue(result["limiting_slope"])
        self.assertEqual(result["ed50"], 10)
        # Independent 1D maximization at each endpoint against the
        # saturated log likelihood of four successes out of five at 10.
        f, y, n = np.asarray(stats.LI[6]).T
        high = 4 * math.log(0.8) + math.log(0.2)
        for bound in result["interval"]:

            def loss(slope):
                z = slope * (f - bound)
                return y @ np.logaddexp(0, -z) + (n - y) @ np.logaddexp(0, z)

            optimum = minimize_scalar(loss, bounds=(0, 100), method="bounded")
            self.assertAlmostEqual(2 * (high + optimum.fun), chi2.ppf(0.95, 1), places=6)
        for ms in (20, 40):
            model = stats.profile(stats.LI[ms])
            self.assertEqual(model["interval"], [None, None])
            # A flat p=0.5 fit is already inside the 95% likelihood set.
            n = sum(n for _, _, n in stats.LI[ms])
            self.assertLess(2 * (model["max_log_likelihood"] + n * math.log(2)), chi2.ppf(0.95, 1))

    def test_ear_observations_are_ranges_and_one_sided_limits(self):
        self.assertEqual(stats.log_gap(2, (None, 4)), 0)
        self.assertEqual(stats.log_gap(13, (8, None)), 0)
        self.assertEqual(stats.log_gap(6.3, (5.5, 8)), 0)
        self.assertAlmostEqual(stats.log_gap(4, (8, None)), -math.log(2))
        self.assertAlmostEqual(stats.log_gap(8, (None, 4)), math.log(2))
        self.assertAlmostEqual(stats.log_gap(11, (5.5, 8)), math.log(11 / 8))

    def test_equal_experiment_weight_is_independent_of_mesh_counts(self):
        one = stats.moments([1])
        many = stats.moments([0.5] * 36)
        self.assertAlmostEqual(stats.equal_rms(one, many), math.sqrt(0.625))


class Thermal(TestCase):
    def test_lumen_is_inside_dermis_in_both_illuminations(self):
        mouse = flow.dorsal(160, 90)
        self.assertEqual(mouse.layers[0].name, "dermis")
        with self.assertRaises(ValueError):
            flow.dorsal(160, 89)
        ear = flow.ear(300, 200)
        self.assertTrue(np.all(ear.epidermis_mm == 0.0175))
        self.assertFalse(flow.labels_for(ear, "blood")[ear.z <= 0.04].any())
        for p in (mouse, ear):
            self.assertAlmostEqual(p.vessels[0].wall_mm, 0.010)
            self.assertEqual(p.vessel_so2, 0.85)
            self.assertEqual(p.dermal_blood, 0.0131)
            self.assertEqual(p.dermal_so2, 0.47)

    def test_history_survives_cooling_but_does_not_leak_into_the_next_trial(self):
        p = flow.dorsal(120, 150, pitch=0.01)
        joules = np.zeros(p.labels.shape)
        joules[flow.labels_for(p, "blood")] = 5e-7
        trial = flow.Exposure(flow.Slice(p, joules, {}, 30.0, "cpu"), 6)
        cold = trial(0.03)
        early, late = trial(1.0)
        self.assertEqual(cold, trial(0.03))
        self.assertEqual(cold[1]["ever_boiled"], 0)
        self.assertEqual(early["blood_peak_c"], 100)
        self.assertGreater(early["ever_boiled"], 0.5)
        self.assertGreaterEqual(late["ever_boiled"], early["ever_boiled"])
        self.assertGreater(late["min_omega"], early["min_omega"])
        self.assertLess(abs(late["heat_error"]), 1e-4)

    def test_search_shares_trials_but_distinguishes_delayed_damage(self):
        seen = set()

        def readout(dose):
            self.assertNotIn(dose, seen)
            seen.add(dose)
            return [
                dict(
                    directions=min(16, int(dose * gain)),
                    blood_peak_c=min(100, 30 + 35 * dose),
                    ever_boiled=min(1, dose / 8),
                    heat_error=0,
                )
                for gain in (0.5, 1)
            ]

        result = flow.thresholds(readout)
        self.assertEqual(result["trials"], len(seen))
        for t, expected in [
            ("20", [2, 16, 24, 32, 2, 4]),
            ("90", [1, 8, 12, 16, 2, 4]),
        ]:
            for (lo, hi), target in zip(result["brackets"][t].values(), expected, strict=True):
                self.assertLess(lo, target)
                self.assertEqual(hi, target)
                self.assertLessEqual(hi - lo, 0.01)


class Record(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DATA / "skin-flow.json").read_text())
        cls.rows = cls.data["rows"]

    def test_every_predefined_geometry_and_time_is_present_once(self):
        expected = set()
        for d, z, t in product((60, 90, 120, 160), (90, 150), (6, 20, 40)):
            expected.add(("li", "window", d, z, t))
        for d, z, t in product((90, 105, 120, 150, 225, 300), (200, 300, 500), (0.45, 1.5)):
            expected.add(("aung", "branch" if d <= 120 else "main", d, z, t))
        for kind, ds in (("arteriole", (35, 65, 95)), ("venule", (65, 95, 125))):
            for d in ds:
                expected.add(("vargas", kind, d, 90, 10))
        got = [
            (r["experiment"], r["vessel"], r["lumen_um"], r["depth_um"], r["pulse_ms"])
            for r in self.rows
        ]
        self.assertEqual(set(got), expected)
        self.assertEqual(len(got), len(expected))
        self.assertEqual(self.data["delays_ms"], [20, 90])
        self.assertEqual(self.data["endpoints"], list(flow.ENDPOINTS))

    def test_real_crossings_and_time_order_for_all_792_brackets(self):
        targets = dict(wall_1=1, wall_8=8, wall_12=12, wall_16=16, blood_100=100, blood_half=0.5)
        for r in self.rows:
            b = r["brackets"]
            for t in ("20", "90"):
                fields = r["responses"][t]
                for name, target in targets.items():
                    lo, hi = b[t][name]
                    self.assertLess(0, lo)
                    self.assertLess(lo, hi)
                    self.assertLessEqual(hi - lo, 0.01)
                    self.assertLess(fields[name][0], target)
                    self.assertGreaterEqual(fields[name][1], target)
                    self.assertLessEqual(b["90"][name][1], b["20"][name][1])
                    d0, d1 = fields["dry_fraction"][name]
                    self.assertLessEqual(0, d0)
                    self.assertLessEqual(d0, d1)
                    self.assertLessEqual(d1, 1)
                low, high = fields["min_omega_at_wall_16"]
                self.assertLess(low, 1)
                self.assertGreaterEqual(high, 1)
                for chain in (
                    ("wall_1", "wall_8", "wall_12", "wall_16"),
                    ("blood_100", "blood_half"),
                ):
                    doses = [b[t][k][1] for k in chain]
                    self.assertEqual(doses, sorted(doses))

    def test_csv_pairs_each_first_crossing_with_its_own_water_loss(self):
        with (DATA / "skin-flow.csv").open(newline="") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 792)
        it = iter(table)
        for row in self.rows:
            for delay, brackets in row["brackets"].items():
                for name, (lo, hi) in brackets.items():
                    line = next(it)
                    for k in (
                        "experiment",
                        "vessel",
                        "lumen_um",
                        "depth_um",
                        "pulse_ms",
                    ):
                        self.assertEqual(line[k], str(row[k]))
                    self.assertEqual(line["endpoint"], name)
                    self.assertEqual(line["post_ms"], delay)
                    self.assertEqual(float(line["fluence_J_cm2"]), (lo + hi) / 2)
                    self.assertEqual(float(line["last_below_J_cm2"]), lo)
                    self.assertEqual(float(line["first_above_or_equal_J_cm2"]), hi)
                    fraction = row["responses"][delay]["dry_fraction"][name][1]
                    self.assertAlmostEqual(
                        float(line["dry_volume_percent"]), 100 * fraction, delta=5.01e-7
                    )

    def test_fixed_parameters_and_ledgers(self):
        for r in self.rows:
            s = r["source"]
            study = r["experiment"]
            self.assertEqual(s["rays"], 1 << 24)
            self.assertEqual(s["spot_mm"], {"aung": 7, "li": 5, "vargas": 3}[study])
            self.assertEqual(s["wavelength_nm"], 532 if study == "vargas" else 595)
            self.assertEqual(r["initial_c"], 33 if study == "vargas" else 30)
            self.assertEqual(s["pitch_um"], 2.5)
            self.assertEqual(s["wall_um"], 10)
            self.assertEqual(s["so2"], 0.47 if r["vessel"] == "venule" else 0.85)
            self.assertLess(abs(s["ledger"]["error"]), 1e-4)
            self.assertLess(r["max_heat_error"], 1e-4)
            self.assertLess(abs(1 - s["relative_area"]), 0.04)

    def test_existing_vargas_six_plus_twenty_ms_match_original_thermal_path(self):
        evidence = json.loads((DATA / "skin-closure.json").read_text())
        reference = {(r["kind"], r["lumen_um"]): r for r in evidence["hamster"]}
        for r in self.rows:
            if r["experiment"] != "vargas":
                continue
            original = reference.pop((r["vessel"], r["lumen_um"]))
            primary = original["dermal_heat"]
            self.assertEqual(r["source"]["ledger"], primary["source"]["ledger"])
            lo0, hi0 = primary["boiling"]["bracket"]
            lo, hi = r["brackets"]["20"]["wall_16"]
            self.assertLess(max(lo, lo0), min(hi, hi0))
        self.assertFalse(reference)

    def test_published_statistics_can_be_rebuilt_from_the_brackets(self):
        rebuilt = flow.report(self.rows)
        self.assertEqual(self.data["comparison"], rebuilt["comparison"])
        for delay, endpoints in rebuilt["log_ratios"].items():
            for name, values in endpoints.items():
                saved = self.data["log_ratios"][delay][name]
                for key in ("li", "aung", "vargas", "li120", "li6", "without"):
                    self.assertEqual(set(saved[key]), set(values[key]))
                    for field, v in values[key].items():
                        self.assertAlmostEqual(v, saved[key][field], places=10)
                for key in (
                    "equal_mean",
                    "equal_sd",
                    "equal_rms",
                    "li120_rms",
                    "li6_rms",
                ):
                    self.assertAlmostEqual(saved[key], values[key], places=10)

    def test_eight_directions_is_closest_overall_but_misses_rabbit_perfusion(self):
        # Check the decision directly from the underlying bracket midpoints.
        # Treat a result inside an imaging interval as zero log distance.
        ref = self.data["references"]
        logs = {}
        for endpoint in self.data["endpoints"]:
            grouped = {s: [] for s in ("li", "aung", "vargas")}
            for r in self.rows:
                study, ms = r["experiment"], r["pulse_ms"]
                f = np.mean(r["brackets"]["90"][endpoint])
                if study == "li":
                    measured = ref["li"]["by_ms"][str(ms)]["ed50"]
                elif study == "vargas":
                    measured = ref["vargas"]["ed50"][r["vessel"]][str(r["lumen_um"])]
                elif ms == 1.5:
                    measured = min(max(f, 5.5), 8.0)
                elif r["vessel"] == "branch":
                    measured = min(f, 4.0)
                else:
                    measured = max(f, 8.0)
                grouped[study].append(math.log(f / measured))
            saved = self.data["log_ratios"]["90"][endpoint]
            mses = []
            for study, values in grouped.items():
                self.assertAlmostEqual(np.mean(values), saved[study]["mean"])
                self.assertAlmostEqual(np.std(values), saved[study]["sd"])
                mses.append(np.mean(np.square(values)))
            logs[endpoint] = math.sqrt(sum(mses) / 3)
            self.assertAlmostEqual(logs[endpoint], saved["equal_rms"])
        self.assertEqual(min(logs, key=logs.get), "wall_8")
        self.assertAlmostEqual(logs["wall_8"], 0.526, places=3)
        w = self.data["log_ratios"]["90"]["wall_8"]
        for study, ratio in (("li", 1.17), ("li120", 1.08), ("aung", 1.99), ("vargas", 0.93)):
            self.assertAlmostEqual(math.exp(w[study]["mean"]), ratio, places=2)
        for name, n in (("wall_8", 10), ("wall_16", 17)):
            dry = [r["responses"]["90"]["dry_fraction"][name][1] for r in self.rows]
            self.assertEqual(sum(v >= 0.5 for v in dry), n)
