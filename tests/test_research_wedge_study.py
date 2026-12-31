"""Fixed trial manifest. These tests read only the development windows."""

import json
from pathlib import Path
from unittest import TestCase

from scripts.research.wedge_study import jobs, ranks, SURFACES, ANGLES, OFFSETS, stamp


class Protocol(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = json.loads(Path("benchmarks/laminar-development.json").read_text())
        cls.plan = jobs(cls.dev)

    def test_no_repeated_trajectory_key(self):
        keys = [j.key for j in self.plan]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(stamp()), 64)

    def test_do_not_optimize_away_poor_access_or_the_opposite_side(self):
        group = [j for j in self.plan if j.group == "nominal"]
        self.assertEqual(len(group), 14 * 4)
        for site in set(j.site for j in group):
            subset = [j for j in group if j.site == site]
            self.assertEqual(set(j.mode for j in subset), {"normal", "flat", "along"})
            self.assertEqual(len({j.seed for j in subset}), 1)
            self.assertEqual(len({j.sample.net for j in subset}), 1)
            self.assertEqual(len({j.sample.thickness for j in subset}), 1)
            self.assertEqual(sum(j.kind == "plate" for j in subset), 1)
            self.assertTrue(all(-0.0001 < j.offset.shift_mm < 0.0001 for j in subset))
        self.assertEqual(
            set(j.site for j in self.plan if j.kind == "curved"), set(SURFACES)
        )
        self.assertEqual(len(SURFACES), 2)

    def test_one_angle_at_a_time_at_matched_thickness(self):
        synthetic = [j for j in self.plan if j.group == "angle" and j.mode == "flat"]
        self.assertEqual(len(synthetic), 1 + 4 * len(ANGLES))
        self.assertEqual(len(set(j.sample.thickness for j in synthetic)), 1)
        for j in synthetic:
            fields = [
                j.sample.outer_x_deg,
                j.sample.outer_y_deg,
                j.sample.inner_x_deg,
                j.sample.inner_y_deg,
            ]
            self.assertLessEqual(sum(a != 0 for a in fields), 1)
            self.assertTrue(all(a == 0 or a in ANGLES for a in fields))

    def test_error_signs_do_not_depend_on_seen_performance(self):
        for d in [-0.5, 0.5]:
            for a in [-2, 2]:
                self.assertIn((d, a), OFFSETS)
        self.assertNotIn((0.0, 0.0), OFFSETS)
        for name in ("flat", "along", "normal"):
            trial = [j for j in self.plan if j.mode == name and j.group == "offset"]
            self.assertEqual(len(trial), 14 * len(OFFSETS))

    def test_all_measured_windows_have_a_declared_foam_and_separate_seeds(self):
        bank = ranks()
        self.assertEqual(len(bank), 24)
        self.assertEqual(len(set(bank.values())), 24)
        self.assertTrue(
            all(j.site in bank or j.group in ("angle", "pitch") for j in self.plan)
        )
