"""The unit of cross-validation uncertainty is a complete grinding condition."""

import json
from math import sqrt
import statistics
import unittest

import numpy as np

from drillbench.studio.contact_law import FROZEN, FORCE_SET, frozen
from scripts.research.freeze_cut import CANDIDATES
from scripts.research.force_set import one_se, lock


class Uncertainty(unittest.TestCase):
    def test_exhaustive_preinspection_list(self):
        self.assertEqual(
            CANDIDATES,
            (
                "size:constant",
                "size:speed",
                "size:bite",
                "size:speed+bite",
                "size-slip:constant",
                "size-slip:speed",
                "size-slip:bite",
                "size-slip:speed+bite",
            ),
        )
        d = json.loads(FROZEN.read_text())
        self.assertEqual(tuple(d["candidates"]), CANDIDATES)
        with self.assertRaises(ValueError):
            one_se({**d["candidates"], "later": d["candidates"]["size:speed"]})

    def test_paired_errors_and_all_within_one_se(self):
        results = json.loads(FROZEN.read_text())["candidates"]
        grouped = {
            k: [sum(np.square(f["log_residual"])) / 2 for f in r["folds"].values()]
            for k, r in results.items()
        }
        best = min(grouped, key=lambda k: statistics.mean(grouped[k]))
        cutoff = statistics.mean(grouped[best]) + statistics.stdev(
            grouped[best]
        ) / sqrt(6)
        kept = [name for name, s in grouped.items() if statistics.mean(s) <= cutoff]
        report = one_se(results)
        self.assertAlmostEqual(cutoff, report["cutoff_mse"], places=13)
        self.assertEqual(kept, report["retained"])
        self.assertEqual(kept, ["size:bite", "size-slip:speed"])
        self.assertEqual(kept, json.loads(FORCE_SET.read_text())["retained"])
        current = lock()
        for name in kept:
            law = frozen(name)
            for k, v in current["coefficients"][name].items():
                self.assertAlmostEqual(v, getattr(law, k), places=5)
        with self.assertRaises(ValueError):
            frozen("size:speed")
