"""Read the public geometry as a new checkout does, without local NIfTI files."""

import json
from pathlib import Path
import unittest

import numpy as np
from drillbench.studio.laminar_window import Envelope, metrics
from scripts.research.laminar_measure import archive
from scripts.research.laminar_reference import PHASES

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


class PublicWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((BENCH / "laminar-development.json").read_text())
        cls.rows = [
            w
            for scan in cls.doc["scans"]
            for w in scan["windows"]
            if w["status"] == "measured"
        ]

    def test_scan_denominators_are_reconstructed_including_omissions(self):
        self.assertEqual(self.doc, archive("development", self.doc["scans"]))
        self.assertEqual(len(self.rows), 42)
        self.assertEqual(self.doc["summary"]["L4"]["measured"], 14)
        self.assertTrue(
            all(
                r["entry_arch_fraction"] < 0.5 and r["entry_lateral_mm"] > 0
                for r in self.rows
            )
        )
        self.assertEqual(
            self.doc["source"]["license"],
            "https://creativecommons.org/licenses/by-sa/4.0/",
        )

    def test_reported_relief_can_be_measured_on_the_shared_pairs(self):
        kept = 0
        for r in self.rows:
            coarse = Envelope.unpack(r["patch"])
            u, v = np.mgrid[-38:39, -66:67] * 0.05
            surface = Envelope(*coarse.at(u, v), 0.05)
            for rect in (True, False):
                m = metrics(surface, rectangle=rect)
                rec = r["rectangle"] if rect else r
                for k, limit in (
                    ("range_mm", 0.00201),
                    ("median_mm", 0.00101),
                    ("inner_span_mm", 0.00101),
                    ("outer_deg", 0.05),
                    ("between_deg", 0.10),
                ):
                    self.assertAlmostEqual(m[k], rec["nominal"][k], delta=limit)
                if not rect and "-L4-" in r["site"]:
                    kept += int(rec["half_voxel"]["min_inner_span_mm"] > 0.6)
        self.assertEqual(kept, 5)

    def test_native_lattice_controls_are_not_CT_samples(self):
        for row in self.rows:
            for kind in ("parallel", "wedge"):
                run = row["controls"][kind]
                self.assertEqual(tuple(r["phase"] for r in run["samples"]), PHASES)
                for result in run["samples"]:
                    for field in ("range_mm", "inner_span_mm"):
                        self.assertLessEqual(
                            result["min_" + field], run["true_" + field] + 1.0e-8
                        )
            flat = row["controls"]["parallel"]
            self.assertEqual(flat["true_range_mm"], 0.0)
            self.assertLess(
                max(x["range_mm"] for x in flat["samples"]), row["nominal"]["range_mm"]
            )
