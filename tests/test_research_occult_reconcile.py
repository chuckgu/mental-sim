"""Independent, public-data checks on the frozen release decision."""

from unittest import TestCase
import subprocess
import sys
from copy import deepcopy
import json

from scripts.research import occult_reconcile as audit


class Decisions(TestCase):
    def test_only_development_endpoints_give_the_limits(self):
        self.assertEqual(audit.bounds(), (64, 322))
        self.assertEqual(audit.area([0, 0, 64, 64]), "dry")
        self.assertEqual(audit.area([322, 540, 322, 322]), "bleeding")
        for v in ([0, 1, 2, 65], [0, 0, 540, 540], [321, 540, 540, 540]):
            self.assertEqual(audit.area(v), "unchecked")
        for v in ([0, 1, 2], [64.0, 0, 0, 0], [0, 0, 0, 541]):
            with self.assertRaises(ValueError):
                audit.area(v)

    def test_colour_is_checked_independently_of_dark_bins(self):
        self.assertEqual(audit.colour([[1.0, 0.9, 0.4]] * 4), "dry")
        self.assertEqual(audit.colour([[0.8, 0.7, 0.6]] * 4), "bleeding")
        self.assertEqual(
            audit.colour([[0.8, 0.7, 0.6]] * 3 + [[1.0, 1.0, 1.0]]), "unchecked"
        )
        with self.assertRaises(ValueError):
            audit.colour([[0.8, 0.7, 1.1]] * 4)

    def test_zero_flow_at_the_observed_pressure_is_not_a_dry_source(self):
        fixture = dict(r_out=0.143, source=8.3, dry=False)
        r = dict(
            end_mmhg=24.0,
            end_ml_min=0.0,
            exposed_mm2=61.0,
            vein_open=True,
            latent_bleed_ml_min=0.88063,
            pressure_suppressed=True,
        )
        self.assertAlmostEqual(audit.latent(fixture, r), 0.88063)
        with self.assertRaises(ValueError):
            audit.latent(fixture, dict(r, latent_bleed_ml_min=0.0))
        with self.assertRaises(ValueError):
            audit.latent(dict(fixture, dry=True), r)
        dry = dict(r, vein_open=False, latent_bleed_ml_min=0.015189)
        self.assertAlmostEqual(
            audit.latent(dict(fixture, dry=True, source=49.1), dry), 0.015189
        )
        with self.assertRaises(ValueError):
            audit.latent(fixture, dict(r, end_mmhg=0.0))

    def test_censored_medians_and_zero_counts(self):
        self.assertIsNone(audit.recovery([None] * 18)["median_s"])
        self.assertEqual(
            audit.recovery([2.0, 1.0, None, None])["median_lower_bound_s"], 2.0
        )
        self.assertEqual(audit.recovery([3.0, 1.0, 2.0, None])["median_s"], 2.5)
        self.assertIsNone(audit.recovery([3.0, 1.0, 2.0, None])["maximum_s"])

    def test_component_order_and_counterfactuals(self):
        part = dict(
            last_four=dict(dust=[150] * 4, blood=[221] * 4, combined=[330] * 4),
            end_dust_fraction=150 / 540,
            dust_required=True,
            dust_sufficient=False,
            blood_only="unchecked",
            dust_only="unchecked",
        )
        self.assertEqual(audit.components(part, False), "bleeding")
        with self.assertRaises(ValueError):
            audit.components(dict(part, dust_required=False), False)
        bad = deepcopy(part)
        bad["last_four"]["blood"][-1] = 450
        with self.assertRaises(ValueError):
            audit.components(bad, False)

    def test_omitted_arms_and_duplicates_do_not_cancel(self):
        self.assertEqual(len(set(audit.design())), 108)
        with self.assertRaises(ValueError):
            audit.index([])
        f = dict(r_out=0.061, source=8.3, dry=False)
        row = dict(fixture=f, strategy="fixed50", results={"wait": {}})
        with self.assertRaises(ValueError):
            audit.index([row] * 108)

    def test_frozen_evidence_does_not_depend_on_the_current_solver(self):
        result = subprocess.run(
            [sys.executable, "-I", "-S", audit.__file__, "--help"],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("colours", result.stdout)
        self.assertEqual(
            audit.digest(json.loads('{"b": 2, "a": 1}')), audit.digest(dict(a=1, b=2))
        )
