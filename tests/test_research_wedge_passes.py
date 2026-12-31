"""The controller sees only its planned margins, encoders and noisy wrist."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

from scripts.research.wedge_cut import Archive, Track
from scripts.research.wedge_study import Job, Wedge, jobs
from scripts.research import wedge_passes as wp


def reading(t, f):
    return wp.Reading(t, t - 0.5, f, 500)


class SampleWindows(TestCase):
    def test_skip_descent_and_turn_then_use_only_central_axial_samples(self):
        normal = Archive(19)
        focus = wp.Axial(19)
        goal = []
        for index in range(5):
            p = np.full((50, 7), -12.0)
            p[:, 1] = np.resize([-1.35, -1.25, 0.3, 1.2, 1.35], 50)
            p[:, 5] = 20.0 if index < 3 else np.linspace(0.12, 0.64, 50)
            if index == 2:
                focus.begin()
            q = normal.read(p)
            np.testing.assert_array_equal(focus.read(p), q)
            if index >= 3:
                goal.extend(
                    (i * 0.002 + 0.002 + index * 0.1, f)
                    for i, f in enumerate(q[:, 5])
                    if i % 5 in (1, 2, 3)
                )
        out = focus.finish()
        self.assertEqual(out.n, 60)
        self.assertAlmostEqual(out.end_s, 0.5)
        self.assertAlmostEqual(out.mean_s, np.mean([s for s, _ in goal]))
        self.assertAlmostEqual(out.force_n, np.mean([f for _, f in goal]))
        # Zeroed before the first motion, not again at every new pass.
        for rate in [-0.03, -0.01, 0.0, 0.01, 0.03]:
            self.assertAlmostEqual(
                out.measured(rate), np.mean([f + rate * s for s, f in goal])
            )

    def test_invalid_window_is_not_zero_contact(self):
        a = wp.Axial(1)
        a.begin()
        a.read(np.zeros((50, 7)))
        with self.assertRaises(ValueError):
            a.finish()

    def test_use_same_direction_only_and_strict_drop(self):
        a, b = reading(2, 1.0), reading(4, 3.0)
        self.assertIsNone(wp.detect([a, b], 0))
        self.assertIsNone(wp.detect([a, b, reading(6, 0.90)], 0))
        hit = wp.detect([a, b, reading(6, 0.79)], 0)
        self.assertAlmostEqual(hit.ratio, 0.79)
        self.assertAlmostEqual(hit.depth_mm, 0.13)
        self.assertAlmostEqual(wp.detect([a, b, reading(6, 0.51)], 0).depth_mm, 0.298)
        self.assertAlmostEqual(wp.detect([a, b, reading(6, 0.02)], 0).depth_mm, 0.32)
        self.assertIsNone(wp.detect([reading(2, 0), b, reading(6, -0.02)], 0))

    def test_positive_drift_can_hide_a_drop_negative_drift_can_invent_one(self):
        first = [reading(22, 0.55), reading(24, 1.2)]
        actual = first + [reading(26, 0.43)]
        intact = first + [reading(26, 0.55)]
        self.assertIsNotNone(wp.detect(actual, 0))
        self.assertIsNone(wp.detect(actual, 0.03))
        self.assertIsNone(wp.detect(intact, 0))
        self.assertIsNotNone(wp.detect(intact, -0.01))


class NoScoreArm:
    """No grid, true surface, registration error or aperture sensor."""

    def __init__(self, loads):
        self.tip = np.array([0.0, -1.5, 5.0])
        self.loads = loads
        self.history = []
        self.archive = self
        self.count = 0
        self.moves = []

    def begin(self):
        pass

    def finish(self):
        item = reading(22.0 + 2 * self.count, self.loads[self.count])
        self.count += 1
        return item

    def go(self, motion):
        self.moves.append(motion)
        self.tip = motion.goal

    def fork(self):
        return deepcopy(self)

    def report(self, reason):
        return dict(reason=reason, last=self.moves[-2].goal.tolist(), count=self.count)


class SameDirectionPlan(TestCase):
    def setUp(self):
        self.track = Track(Wedge(thickness=8, inner_y_deg=20), "along")

    def test_fourth_path_needs_no_referee_and_finishes_one_more_pass(self):
        arm = NoScoreArm([0.55, 1.2, 0.43, 0.3])
        variants = wp.compare(arm, self.track, {"a": 0.0, "b": 0.03})
        a = variants["a"]
        self.assertEqual(a["count"], 3)
        self.assertEqual(a["alarm_s"], 26.0)
        self.assertEqual(a["packet_s"], 26.0)
        depth = 0.13 + 0.6 * (0.79 - 0.43 / 0.55)
        self.assertAlmostEqual(a["reset_mm"], 0.75 + depth)
        self.assertAlmostEqual(a["pass_ratio"], 0.43 / 0.55)
        np.testing.assert_allclose(
            a["last"], self.track.pose(a["last"][1], 0.75 - (0.45 - depth))
        )
        self.assertEqual(variants["b"]["count"], 4)
        self.assertEqual(variants["b"]["alarm_s"], 28.0)
        self.assertEqual(a["readings"], variants["b"]["readings"][:3])
        self.assertEqual(
            wp.compare(NoScoreArm(arm.loads), self.track, {"a": 0.0})["a"], a
        )

    def test_lift_without_a_final_cut_only_below_the_saturation_ratio(self):
        for q in (0.0, 0.449999, 0.45, 0.7):
            with self.subTest(q=q):
                arm = NoScoreArm([1.0, 3.0, q])
                rows = wp.compare(arm, self.track, {"passes": 0.0, "guard": 0.0})
                normal, guard = rows["passes"], rows["guard"]
                self.assertEqual(guard["readings"], normal["readings"])
                self.assertEqual(guard["alarm_s"], normal["alarm_s"])
                self.assertEqual(guard["pass_ratio"], q)
                self.assertEqual(guard["lift_early"], q < 0.45)
                if q < 0.45:
                    self.assertEqual(guard["reason"], "pass_lift")
                    self.assertIsNone(guard["reset_mm"])
                    np.testing.assert_allclose(guard["last"], arm.tip)
                    self.assertNotEqual(guard["last"][1], normal["last"][1])
                    with self.assertRaises(ValueError):
                        wp.verify(guard, 0)
                else:
                    self.assertEqual(guard, normal)
                wp.verify(guard, 0, guard=True)
                with self.assertRaises(ValueError):
                    wp.verify(
                        dict(guard, lift_early=not guard["lift_early"]), 0, guard=True
                    )

    def test_guard_is_a_paired_no_drift_variant_without_selecting_sites(self):
        job = Job("nominal", "005-L4-R", "along", self.track.w)
        for j in (job, replace(job, group="offset"), replace(job, site="unknown-L4-R")):
            self.assertEqual(wp.variants(j), dict(wp.rates(j), guard=0.0))
        self.assertEqual(wp.variants(replace(job, mode="normal")), {})

    def test_recording_the_zero_drift_traversals_cannot_change_any_motion(self):
        arm = NoScoreArm([0.55, 1.2, 0.43, 0.3])
        conditions = {"passes": 0.0, "passes_p30": 0.03}
        without = wp.compare(deepcopy(arm), self.track, conditions)
        views = []

        def record(arm, level):
            views.append((arm.count, level))
            return "the controller must ignore this"

        recorded = wp.compare(arm, self.track, conditions, observe=record)
        self.assertEqual(recorded, without)
        self.assertEqual([c for c, _ in views], [1, 2, 3, 3])
        self.assertAlmostEqual(views[-1][1], recorded["passes"]["reset_mm"] - 0.45)

    def test_full_horizon_does_not_imply_success(self):
        record = wp.compare(NoScoreArm([0.7] * 14), self.track, {"a": 0.0})["a"]
        self.assertEqual(len(record["readings"]), 14)
        self.assertEqual(record["reason"], "no_drop")
        self.assertIsNone(record["reset_mm"])
        self.assertIsNone(record["alarm_s"])
        with self.assertRaises(ValueError):
            wp.compare(NoScoreArm([]), Track(self.track.w, "flat"), {"a": 0.0})

    def test_drift_only_on_nominal_development_pairs(self):
        entries = jobs(
            json.loads(Path("benchmarks/laminar-development.json").read_text())
        )
        scenes = [j for j in entries if wp.rates(j)]
        self.assertEqual(len(scenes), 126)
        self.assertEqual(sum(len(wp.rates(j)) for j in scenes), 126 + 14 * 4)
        for j in scenes:
            self.assertEqual(j.mode, "along")
            self.assertEqual(j.kind, "wedge")
            self.assertEqual(wp.rates(j)["passes"], 0.0)
            if j.group == "nominal":
                self.assertEqual(
                    set(wp.rates(j).values()), {0.0, 0.01, -0.01, 0.03, -0.03}
                )
            self.assertEqual(wp.rates(replace(j, site="unknown-L4-R")), {"passes": 0.0})
        self.assertFalse(wp.rates(Job("angle", "demo", "along", self.track.w)))

    def test_receipt_detects_changed_drift_time_and_earlier_crossing(self):
        r = wp.compare(NoScoreArm([0.55, 1.2, 0.43, 0.3]), self.track, {"a": 0.03})["a"]
        wp.verify(r, 0.03)
        for field in ("pass_ratio", "alarm_s", "reset_mm", "drift_n_s"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                wp.verify(dict(r, **{field: -1}), 0.03)
        changed = deepcopy(r)
        changed["readings"][2] = asdict(reading(26, 0.1))
        with self.assertRaises(ValueError):
            wp.verify(changed, 0.03)
