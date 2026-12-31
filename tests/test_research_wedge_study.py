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

    def test_only_requested_offset_pairs_and_no_held_out_tilt(self):
        from scripts.research.wedge_study import modes

        expected = {(s * m, 0) for m in (0.25, 0.5) for s in (-1, 1)}
        expected.update((s * 0.5, r * 2) for s in (-1, 1) for r in (-1, 1))
        self.assertEqual(set(OFFSETS), expected)
        self.assertEqual(len(OFFSETS), 8)
        self.assertEqual(modes("development"), ("flat", "along", "normal"))
        self.assertEqual(modes("evaluation"), ("flat", "along"))
        self.assertEqual(len(self.plan), 479)

    def test_height_observers_do_not_get_the_evaluation_labels(self):
        from scripts.research.wedge_study import correction, targets, controller_stamp

        corrected = [j for j in self.plan if correction(j)]
        self.assertEqual(len(corrected), 14 * 9)
        self.assertTrue(all(j.kind == "wedge" and j.mode == "along" for j in corrected))
        self.assertEqual(sum("anchor55" in targets(j) for j in corrected), 14 * 3)
        for key in ("inspect02_55", "inspect10_55"):
            self.assertEqual(
                [j for j in corrected if key in targets(j)],
                [j for j in corrected if "anchor55" in targets(j)],
            )
        self.assertTrue(
            all({"anchor", "inspect02", "inspect10"} <= targets(j) for j in corrected)
        )
        self.assertTrue(all(not targets(j) for j in self.plan if not correction(j)))
        self.assertEqual(len(controller_stamp()), 64)

    def test_only_the_dual_development_receipts_can_supply_both_depths(self):
        from scripts.research import wedge_study as ws

        j = next(j for j in self.plan if "anchor55" in ws.targets(j))
        cfg = ws.extended_input({"physics": "unchanged"}, j)
        prior = dict(cfg, controller=ws.PAIRED_STAMP)
        old = {
            "anchor",
            "anchor45",
            "inspect02",
            "inspect02_45",
            "inspect10",
            "inspect10_45",
        }
        raw = {k: dict(trace=k) for k in old}
        names = ws.height_names({"input": prior, "results": raw}, j, cfg)
        self.assertEqual(names["anchor45"], "anchor")
        self.assertEqual(names["anchor"], "anchor55")
        self.assertEqual(names["inspect10_45"], "inspect10")
        self.assertEqual(names["inspect02"], "inspect02_55")
        self.assertEqual(set(names.values()), ws.targets(j))
        for mismatch in [
            dict(prior, physics="different"),
            dict(prior, controller="unknown"),
            dict(prior, reference=False),
        ]:
            with self.assertRaises(ValueError):
                ws.height_names({"input": mismatch, "results": raw}, j, cfg)
        with self.assertRaises(ValueError):
            ws.height_names({"input": prior, "results": {"anchor": {}}}, j, cfg)
        offset = next(
            x for x in self.plan if ws.correction(x) and "anchor55" not in ws.targets(x)
        )
        with self.assertRaises(ValueError):
            ws.height_names(
                {"input": dict(prior, reference=False), "results": raw},
                offset,
                dict(cfg, reference=False),
            )

    def test_pre_045_pairs_are_not_a_fallback_for_a_future_controller(self):
        from scripts.research import wedge_study as ws

        j = next(x for x in self.plan if "anchor55" in ws.targets(x))
        cfg = ws.extended_input({"physics": "unchanged"}, j)
        old = {
            "anchor",
            "anchor45",
            "inspect02",
            "inspect02_45",
            "inspect10",
            "inspect10_45",
        }
        receipt = dict(
            input=dict(cfg, controller=ws.PAIRED_STAMP), results=dict.fromkeys(old, {})
        )
        with self.assertRaises(ValueError):
            ws.height_names(receipt, j, dict(cfg, controller="future"))

    def test_only_the_shaft_radius_from_the_water_solver_enters_the_cut_hash(self):
        from unittest.mock import patch
        from drillbench.studio import current
        from scripts.research import wedge_study as study

        self.assertNotIn("drillbench/studio/current.py", study.MECHANICS)
        self.addCleanup(stamp.cache_clear)
        initial = stamp()
        with patch.object(current, "SHAFT", current.SHAFT + 0.01):
            stamp.cache_clear()
            self.assertNotEqual(stamp(), initial)
        stamp.cache_clear()
        self.assertEqual(stamp(), initial)
