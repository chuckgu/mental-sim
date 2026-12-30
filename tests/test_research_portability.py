"""Host-independent public assets and strict, host-specific replay evidence."""

import json
import unittest

import numpy as np

from drillbench.atlas import scans
from drillbench.studio import fixtures


class PublicCenters(unittest.TestCase):
    def test_public_sources_have_one_reference_center_per_case(self):
        self.assertEqual(
            set(json.loads(fixtures.ORIGINS.read_bytes())), set(fixtures.CASES)
        )
        for case in fixtures.ready_cases():
            root = fixtures.ASSETS if case in fixtures.DEVELOPMENT else fixtures.EXTRA
            with np.load(root / f"{case}.npz", allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
            self.assertEqual(fixtures.origin(case), meta["origin_l4_ras_mm"])

    def test_roundoff_for_public_pairs_and_independent_custom_origins(self):
        computed = np.array([38.03909580908642, 203.57449976431892, 611.0354991925927])
        public = fixtures.origin("254")
        self.assertNotEqual(list(computed), public)
        self.assertEqual(list(scans._origin(computed, public)), public)
        self.assertEqual(list(scans._origin(computed, None)), list(computed))
        self.assertNotEqual(list(computed), public)
        with self.assertRaises(ValueError):
            fixtures.origin("local-private")

    def test_unrelated_or_malformed_coordinates_are_rejected(self):
        for incorrect in (
            [5000, 10, 1.0000001],
            [np.nan, 10, 1],
            [5000],
            [[5000, 10, 1]],
        ):
            with self.subTest(origin=incorrect), self.assertRaises(ValueError):
                scans._origin(np.array([5000, 10, 1.0]), incorrect)
        with self.assertRaises(ValueError):
            scans._origin(np.array([np.inf, 10, 1.0]), [np.inf, 10, 1])
