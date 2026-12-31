"""A clinical threshold is not inferred from a simulated comparison."""

from unittest import TestCase
from scripts.research.rf_results import summarize, pair, counts, results


def record(key="base", n=3):
    heat = dict(
        tissue_j=2.4,
        saline_j=9.0,
        csf_j=0.6,
        solid_vapor_j=0.8,
        backing_vapor_j=0.2,
        liquid_vapor_j=3.0,
        liquid_condensed_j=1.1,
    )
    now = dict(
        electrical_j=12.0,
        energy=heat,
        latent_bleed_ml_min=0.1001,
        nerve_dose=0.8,
        front_mm=[0.0, 0.2],
        liquid_peak_c=[60.0, 88.0],
        on_inlet_ml_min=170.0,
        hydraulics=dict(blood_ml=0.5),
    )
    later = dict(
        now,
        latent_bleed_ml_min=0.099,
        nerve_dose=1.2,
        front_mm=[0.6, 0.3],
        energy=dict(heat, liquid_vapor_j=3.25),
    )
    score = dict(
        decision=now,
        final=later,
        finish="dry",
        followed=True,
        missed_bleed=True,
        unnecessary_handoff=False,
        unchecked=False,
        pressure_alarm=False,
        nerve_alarm=True,
        joint_success=False,
        below_limit=False,
    )
    return dict(
        case=dict(n=n, key=key, cut=True, pattern="single", watts=20),
        readout=dict(
            first_rim_s=[None, 2.2],
            below_limit_s=None,
            rise_1s_c=1.2,
            final_dark_cells=[12, 14, 18, 19],
        ),
        summary=score,
    )


class Results(TestCase):
    def test_cooling_does_not_retroactively_cure_the_decision(self):
        x = summarize(record())
        self.assertEqual(x["latent_ml_min"], 0.1001)
        self.assertEqual(x["front_mm"], [0.0, 0.2])
        self.assertEqual(x["cooled_front_mm"], [0.6, 0.3])
        self.assertIsNone(x["first_rim_s"][0])
        self.assertTrue(x["late_threshold"])
        self.assertTrue(x["delayed_alarm"])
        self.assertTrue(x["missed_bleed"])
        self.assertFalse(x["combined_physics"])
        self.assertEqual(x["phase_j"], [0.8, 0.2, 3.25])
        self.assertAlmostEqual(x["saline_fraction"], 0.75)
        self.assertAlmostEqual(x["tissue_fraction"], 0.2)
        self.assertIsNone(x["rise_after_1s_power_c"])

    def test_rest_has_no_inferred_fraction_and_no_phantom_comparison(self):
        a = record("off")
        for key in ["decision", "final"]:
            a["summary"][key].update(electrical_j=0.0, liquid_peak_c=[None, None])
        r = summarize(a)
        self.assertIsNone(r["saline_fraction"])
        self.assertIsNone(r["tissue_fraction"])
        self.assertIsNone(r["rise_after_1s_power_c"])

    def test_no_assumption_about_a_stopped_or_short_pulse(self):
        a = record("long")
        a["case"]["pattern"] = "long"
        a["summary"]["decision"]["site_time_s"] = [1.0, 1.0]
        self.assertEqual(summarize(a)["rise_after_1s_power_c"], 1.2)
        a["summary"]["decision"]["site_time_s"] = [0.2, 0.0]
        self.assertIsNone(summarize(a)["rise_after_1s_power_c"])
        a["summary"]["followed"] = False
        self.assertFalse(summarize(a)["late_threshold"])

    def test_resolution_pair_keeps_missing_onsets_and_exact_labels(self):
        a = record()
        b = record(n=6)
        b["summary"]["decision"]["front_mm"] = [0.1, 0.3]
        b["readout"]["first_rim_s"] = [0.2, 2.3]
        b["summary"]["finish"] = "unchecked"
        z = pair(summarize(a), summarize(b))
        self.assertAlmostEqual(z["front_delta_mm"][0], 0.1)
        self.assertIsNone(z["onset_delta_s"][0])
        self.assertAlmostEqual(z["onset_delta_s"][1], 0.1)
        self.assertTrue(z["changed_finish"])
        for other in (record("wet", 6), record(n=3), record(n=9)):
            with self.assertRaises(ValueError):
                pair(summarize(a), summarize(other))
        b["case"]["watts"] = 40
        with self.assertRaises(ValueError):
            pair(summarize(a), summarize(b))

    def test_never_pool_intact_controls_and_grids(self):
        a = record()
        b = record("intact")
        b["case"]["cut"] = False
        c = record(n=6)
        one, two, three = map(summarize, [a, b, c])
        self.assertEqual(counts([one])["missed_bleed"], 1)
        for group in ([one, two], [one, three], []):
            with self.assertRaises(ValueError):
                counts(group)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            results(dict(profile={}, rows=[a]))

    def test_reconcile_published_trials_and_preserve_both_kinds_of_error(self):
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "benchmarks" / "rf-trials.json"
        archive = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(archive["prior_count"], 19)
        self.assertTrue(
            all("trace" not in row and "updates" not in row for row in archive["rows"])
        )
        report = results(archive)
        self.assertEqual(report["audit"]["trials"], 31)
        self.assertFalse(report["audit"]["checked_traces"])
        coarse = report["strata"]["cut_3"]
        self.assertEqual(
            (coarse["trials"], coarse["below_limit"], coarse["joint_success"]),
            (25, 14, 12),
        )
        self.assertEqual(
            (
                coarse["missed_bleed"],
                coarse["unnecessary_handoff"],
                coarse["unchecked"],
            ),
            (1, 1, 7),
        )
        switched = [p["key"] for p in report["resolutions"] if p["changed_success"]]
        self.assertEqual(switched, ["three"])
        self.assertEqual(sum(x["limited_s"] > 0 for x in report["rows"]), 3)
