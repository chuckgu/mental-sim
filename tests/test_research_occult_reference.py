"""The spatial decision is fixed before evaluation and uses no benchmark data."""

from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

from scripts.research import occult_fit
from scripts.research.occult_area import Bounds, VALID
from scripts.research.occult_policy import Policy, fixtures
from scripts.research.occult_runs import compute


class PublishedDevelopment(TestCase):
    def test_every_strategy_uses_the_same_frozen_limits_from_only_eight_movies(self):
        rule = occult_fit.frozen()
        self.assertIsInstance(rule, Bounds)
        data = json.loads(occult_fit.DEVELOPMENT.read_bytes())
        samples = [occult_fit.Example(**r) for r in data["examples"]]
        self.assertEqual(len(samples), 8)
        self.assertEqual(len([x for x in samples if x.dry]), 4)
        self.assertFalse({f.r_out for f in fixtures()} & {x.r_out for x in samples})
        self.assertEqual(
            rule.dry_max, max(n for x in samples if x.dry for n in x.counts[-4:])
        )
        self.assertEqual(
            rule.vein_min, min(n for x in samples if not x.dry for n in x.counts[-4:])
        )
        self.assertEqual(data["valid_bins"], VALID)
        for style in ("fixed50", "fixed75", "colour50", "colour60", "hold"):
            self.assertEqual(Policy(style, "area").occlusion.rule, rule)
        wet = next(x for x in samples if not x.dry)
        samples[0] = replace(wet, r_out=0.061)
        with self.assertRaises(ValueError):
            occult_fit.limits(samples)

    def test_failure_to_verify_threshold_stops_generation_before_writes(self):
        with patch.object(occult_fit, "FROZEN_SHA256", "a corrupted reference"):
            with self.assertRaises(ValueError):
                compute(None, None, [])
