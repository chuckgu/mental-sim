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


class Comparison(unittest.TestCase):
    def test_traces_detect_tampering_and_distinguish_discrete_actions(self):
        from copy import deepcopy
        from drillbench.studio.core import Runtime, score
        from scripts.research.portability import validate, compare_rows

        engine = Runtime()
        project = engine.open("005", "rig_goal")
        rows = list(engine.trace(project, 0))
        trial = dict(project=project, rows=rows, score=score(rows))
        validate(trial, project)
        changed = deepcopy(trial)
        changed["rows"][3]["request"] = "invalid"
        changed["rows"][5]["force"] += 0.25
        with self.assertRaises(ValueError):
            validate(changed, project)
        diffs = {}
        self.assertEqual(compare_rows(rows, changed["rows"], diffs), 1)
        self.assertAlmostEqual(diffs["force"], 0.25)
        for key, value in (("case", "034"), ("lag", 1)):
            wrong = dict(project)
            wrong[key] = value
            with self.assertRaises(ValueError):
                validate(trial, wrong)

    def test_mechanics_count_threshold_changes_even_for_tiny_values(self):
        from scripts.research.portability import compare_signals
        from drillbench.studio.instrument import COUNT

        a = dict(
            clearance_mm=np.zeros(COUNT), guard_overlap=np.zeros(COUNT, dtype=bool)
        )
        b = {k: v.copy() for k, v in a.items()}
        b["guard_overlap"][5] = True
        b["clearance_mm"][3] = -1e-16
        diffs = {}
        self.assertEqual(compare_signals(a, b, diffs), (1, 1))
        self.assertEqual(diffs["clearance_mm"], 1e-16)
        b["clearance_mm"][4] = np.nan
        with self.assertRaises(ValueError):
            compare_signals(a, b, {})

    def test_missing_references_are_not_a_comparison(self):
        from unittest.mock import patch
        from scripts.research import portability

        with patch.object(portability, "references", return_value=[]):
            with self.assertRaises(ValueError):
                portability.controls("precision")
