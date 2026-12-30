"""Pair base and follow-up trials by normalized clock, not by performance."""

from unittest import TestCase
from copy import deepcopy
import json
from pathlib import Path


def original():
    p = Path(__file__).resolve().parents[1] / "benchmarks" / "lavage_controls.json"
    return next(
        c
        for c in json.loads(p.read_text())["cells"]
        if c["choice"] == "inside" and c["path"] == "narrow" and c["withdraw"]
    )


class Changes(TestCase):
    def test_time_offset_is_scaled_before_pairing(self):
        from scripts.research.wash_effects import pair

        a = original()
        b = deepcopy(a)
        b["half"] = True
        b["offset_us"] = [x // 2 for x in a["offset_us"]]
        b["measurements"][0]["end_floor_visible"] += 0.05
        r = pair(a, b, "time")
        self.assertAlmostEqual(r["delta"]["end_floor_visible"]["mean"], 0.005)
        self.assertEqual(r["delta"]["aspirated"]["sd"], 0.0)
        b["offset_us"][2] += 1
        with self.assertRaises(ValueError):
            pair(a, b, "time")

    def test_conditional_repeats_do_not_create_extra_pairs(self):
        from scripts.research.wash_effects import pair

        a = original()
        b = deepcopy(a)
        b["variation"] = "sizes-half"
        b["repeated"] = True
        b["offset_us"] += list(range(500, 10000, 1000))
        b["measurements"].extend(deepcopy(a["measurements"][:10]))
        for v in b["measurements"][10:]:
            v["end_floor_visible"] = 0.0
        r = pair(a, b, "release")
        self.assertEqual(r["delta"]["end_floor_visible"], dict(mean=0.0, sd=0.0, n=10))
        self.assertEqual(r["recovery_s"]["attempts"], 20)

    def test_incomplete_pairs_and_material_record_mismatches_are_rejected(self):
        from scripts.research.wash_effects import pair

        a = original()
        b = deepcopy(a)
        b["variation"] = "marrow-930"
        q = b["measurements"][0]
        for field, key in (
            ("water_ml", "inlet"),
            ("mineral_mm3", "suspended"),
            ("marrow_mm3", "aspirated"),
        ):
            q[field][key] += 0.1
            with self.assertRaises(ValueError):
                pair(a, b, "release")
            q[field][key] -= 0.1
        b["offset_us"].pop()
        with self.assertRaises(ValueError):
            pair(a, b, "release")
