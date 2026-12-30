"""Paid travel and original insertion motion of the synthetic instrument guide."""

import hashlib
import json
import math
from pathlib import Path
from unittest import TestCase
import numpy as np

from drillbench.studio.probe_path import (
    programme,
    TARGETS,
    guide,
    station,
    refine,
    CLEARANCE_Z,
)
from drillbench.studio.window import Access, Chamber, check_position, PARK_Z, MAX_SPEED
from drillbench.studio.ligament import Contact


class Guide(TestCase):
    def test_original_probe_trace_is_preserved(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks/insert_balance.json"
        for trial in json.loads(path.read_text())["trials"]:
            h = hashlib.sha256()
            for label, tip, last in programme(trial["cut"], trial["dt_s"]):
                h.update(np.asarray((*tip.tip_mm, tip.radius_mm), "<f8").tobytes())
            self.assertEqual(h.hexdigest(), trial["movement"])

    def test_transfer_lifts_first_and_cannot_be_instantaneous(self):
        for dt in (0.0005, 0.001):
            a = TARGETS["first"]
            for name in ("second", "first", "lift"):
                steps = 0
                while station(a) != name:
                    b = guide(a, name, dt)
                    check_position(b)
                    self.assertLessEqual(
                        math.dist(a.tip_mm, b.tip_mm), dt * MAX_SPEED + 1e-9
                    )
                    if a.tip_mm[1] != b.tip_mm[1]:
                        self.assertGreaterEqual(
                            min(a.tip_mm[2], b.tip_mm[2]), CLEARANCE_Z
                        )
                    self.assertNotEqual(a, b)
                    a = b
                    steps += 1
                    self.assertLess(steps * dt, 1)
                self.assertGreaterEqual(steps * dt, 0.67)
            self.assertEqual(a.tip_mm[2], PARK_Z)

    def test_reversing_in_flight_and_invalid_motion(self):
        a = TARGETS["first"]
        for i in range(350):
            a = guide(a, "second", 0.001)
        self.assertEqual(station(a), "moving")
        for i in range(500):
            a = guide(a, "first", 0.001)
        self.assertEqual(a, TARGETS["first"])
        self.assertRaises(ValueError, guide, a, "unknown", 0.001)
        self.assertRaises(ValueError, guide, a, "lift", 0.02)
        self.assertRaises(ValueError, guide, Contact(a.tip_mm, "blade"), "first", 0.001)

    def test_refinement_keeps_the_exact_same_milled_cells(self):
        box = Chamber()
        x, y, z = box.xyz
        mask = (abs(x) > 2) & (abs(x) < 5) & (abs(y) < 4) & (z < 0) & (z > -6)
        a = Access(box, mask, {})
        b = refine(a)
        self.assertEqual(b.box.pitch, box.pitch / 2)
        self.assertAlmostEqual(a.gap_mm, b.gap_mm)
        self.assertEqual(np.count_nonzero(b.stock), 8 * np.count_nonzero(a.stock))
        for i, j, k in np.ndindex(2, 2, 2):
            np.testing.assert_array_equal(
                b.stock[1 + i : -1 : 2, 1 + j : -1 : 2, 1 + k : -1 : 2],
                a.stock[1:-1, 1:-1, 1:-1],
            )
        self.assertRaises(ValueError, refine, b)
