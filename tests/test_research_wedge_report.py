"""Truth belongs to scoring only. Check public counts against trace geometry."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts.research.wedge_cut import Recorder
from scripts.research.wedge_pose import Mount
from scripts.research.wedge_report import (
    audit,
    assess,
    table,
    digest,
    STOP_GAPS,
    paired,
    clearance,
    limits,
    sensitivity,
)
from scripts.research.wedge_study import Job, Wedge, fingerprint, paths, stamp


def trial(peak=0.2, area=8.0, reason="planned", access=None):
    finish = 1.0 if area >= 8.0 else None
    return dict(
        peak_mm=peak,
        area_mm2=area,
        target_s=finish,
        end_peak_mm=peak,
        first_s=0.2 if area else None,
        fixed_target_s=finish,
        fixed_peak_mm=peak,
        fixed_area_mm2=area,
        reason=reason,
        shaft_s=None,
        alarm_s=None,
        packet_s=None,
        access=access,
        elapsed_s=2.0,
    )


class Summary(TestCase):
    def test_paired_guard_counts_under_opening_even_when_exposures_fall(self):
        from scripts.research.wedge_report import withdrawal

        def matched(a, b, lift=True):
            return {"results": {"passes": a, "guard": dict(b, lift_early=lift)}}

        late = trial()
        late.update(end_peak_mm=0.601)
        early = trial(0.7)
        short = trial(0.3, area=7.0)
        items = [
            matched(late, short),
            matched(early, early, False),
            matched(early, trial(0.5)),
        ]
        items[2]["results"]["guard"]["elapsed_s"] = 1.5
        items.append({"results": {"flat": trial()}})
        stats = withdrawal(items)
        self.assertEqual(stats["n"], 3)
        self.assertEqual(stats["withdrew"], 2)
        self.assertEqual(stats["avoided_hit"], 1)
        self.assertEqual(stats["avoided_end_hit"], 2)
        self.assertEqual(stats["lost_goal"], 1)
        self.assertEqual(stats["new_goal"], 0)
        self.assertEqual(stats["median_saved_s"], 0.25)
        self.assertIsNone(withdrawal([matched(late, late, False)])["median_saved_s"])

    def test_undershoot_and_late_hit_are_both_visible(self):
        a = trial(0.4)
        a["end_peak_mm"] = 1.1
        b = trial(0.6)
        c = trial(-0.1, 0.0)
        d = trial(0.8, 2.0)
        e = trial(0.5, 10.0, "planned", {"upper": -0.1})
        s = assess([a, b, c, d, e])
        self.assertEqual(
            [
                s[k]
                for k in (
                    "n",
                    "opened",
                    "short",
                    "hit",
                    "end_hit",
                    "joint",
                    "blocked",
                    "accessible",
                )
            ],
            [5, 3, 2, 2, 3, 2, 1, 1],
        )
        self.assertEqual(s["gaps"], [4, 4, 4, 2, 0])
        self.assertEqual(tuple(STOP_GAPS), (0.1, 0.2, 0.3, 0.6, 1.0))

    def test_off_window_holes_do_not_make_fixed_opening(self):
        a = trial(0.41, 10.0)
        a.update(fixed_target_s=None, fixed_area_mm2=6.0, fixed_peak_mm=0.73)
        d = assess([a])
        self.assertEqual(d["joint"], 1)
        self.assertEqual(d["fixed_joint"], 0)
        self.assertEqual(d["fixed_hit"], 1)
        self.assertEqual(d["fixed_opened"], 0)

    def test_alarming_early_and_missing_are_different(self):
        x, y, z = trial(), trial(), trial(area=0.0)
        x.update(alarm_s=0.18, packet_s=0.2)
        z.update(alarm_s=0.85, packet_s=0.9)
        s = assess([x, y, z])
        self.assertEqual(
            [s[k] for k in ("signals", "early", "early_action", "missed")], [2, 2, 1, 1]
        )

    def test_unsafe_approach_and_uncertain_access(self):
        self.assertFalse(clearance(trial(access={"upper": -0.31})))
        self.assertFalse(clearance(trial(access={"upper": None})))
        self.assertTrue(clearance(trial(access={"upper": 0.31})))
        self.assertFalse(clearance(trial(reason="stem")))

    def test_one_paired_row_per_anatomy_and_method(self):
        meta = dict(
            group="nominal",
            site="a",
            kind="wedge",
            mode="flat",
            offset={"shift_mm": 0.0, "pitch_deg": 0.0},
        )
        r = dict(job=meta, results={"flat": trial(0.6)})
        s = dict(job=dict(meta, kind="plate"), results={"flat": trial(0.4)})
        p = paired([s, r])
        self.assertEqual(p["wedge"]["flat"]["hit"], 1)
        self.assertEqual(p["plate"]["flat"]["hit"], 0)
        self.assertRaises(ValueError, paired, [s, r, r])
        self.assertRaises(ValueError, paired, [s])

    def test_never_interpolate_a_failed_gap_or_unseen_shift(self):
        counts = [(0.0, 3, 3), (0.125, 3, 3), (0.25, 2, 3), (0.50, 3, 3)]
        self.assertEqual(limits(counts), 0.125)
        self.assertIsNone(limits([(0.0, 2, 3), (0.125, 3, 3)]))

    def test_error_grid_keeps_both_signs_and_the_nominal_reference(self):
        def row(group, z, t, v):
            return dict(
                job=dict(
                    group=group,
                    site="a",
                    kind="wedge",
                    mode="normal",
                    offset=dict(shift_mm=z, pitch_deg=t),
                ),
                results={"normal": v},
            )

        records = [
            row("nominal", 0, 0, trial()),
            row("offset", -0.5, 2, trial(area=0)),
            row("offset", 0.5, 2, trial(0.65)),
        ]
        self.assertEqual(len(table(records, "nominal", "wedge")["normal"]), 1)
        status = sensitivity(records)
        self.assertEqual(status["0/0"]["normal"]["joint"], 1)
        self.assertEqual(status["0.5/2"]["normal"]["n"], 2)
        self.assertEqual(status["0.5/2"]["normal"]["hit"], 1)
        self.assertEqual(status["0.5/2"]["normal"]["short"], 1)
        signed = sensitivity(records, signed=True)
        self.assertEqual(signed["-0.5/2"]["normal"]["short"], 1)
        self.assertEqual(signed["0.5/2"]["normal"]["hit"], 1)
        self.assertEqual(signed["0.5/2"]["normal"]["n"], 1)


class LocalReceipt(TestCase):
    def test_recompute_first_opening_from_positions_and_reject_modified_records(self):
        j = Job("angle", "zero", "normal", Wedge(net=24), "synthetic")
        r = Recorder(Mount(j.sample, normal=True))
        r.append(
            np.array([[0, 0, -3.7], [0, 0, -4.6]]),
            np.array([0.002, 0.004]),
            np.array([0.0, 8.0]),
        )
        data = r.read()
        report = dict(**r.finish(), trace=fingerprint(data), reason="planned")
        rec = dict(
            input=dict(job=asdict(j), seed=j.seed, physics=stamp()),
            angle_deg=0.0,
            results={"normal": report},
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            p, q = paths(root, j)
            p.write_text(json.dumps(rec))
            np.savez_compressed(q, normal=data)
            item = audit(root, j)
            self.assertEqual(item["results"]["normal"]["peak_mm"], 1.65 - (-4.6 + 6.0))
            self.assertEqual(digest(item), digest(audit(root, j)))
            report["peak_mm"] = 0.35
            p.write_text(json.dumps(rec))
            self.assertRaises(ValueError, audit, root, j)
            report["peak_mm"] = r.finish()["peak_mm"]
            p.write_text(json.dumps(rec))
            np.savez_compressed(q, normal=data + 1.0e-8)
            self.assertRaises(ValueError, audit, root, j)


class ThresholdChecks(TestCase):
    def test_a_non_signal_control_cannot_be_counted_as_a_miss(self):
        r = trial()
        r["monitor"] = False
        s = assess([r])
        for metric in ["early", "early_action", "missed", "signals"]:
            self.assertIsNone(s[metric])

    def test_distinguish_failed_approach_from_shortfall_and_late_exposure(self):
        data = [
            trial(0.7, 7.0, reason="stem"),
            trial(0.3, 11.0, access={"upper": -0.2}),
            trial(-0.05, 0.0, access={"upper": None}),
        ]
        s = assess(data)
        self.assertEqual(s["hit_short"], 1)
        self.assertEqual(s["stem"], 1)
        self.assertEqual(s["unobserved"], 1)
        self.assertEqual(s["interference"], 1)

    def test_only_the_largest_contiguous_magnitude_passes_all_cases(self):
        from scripts.research.wedge_report import robustness

        metrics = {
            "0/0": dict(normal=assess([trial()])),
            "0/1": dict(normal=assess([trial(), trial()])),
            "0/2": dict(normal=assess([trial(), trial(0.62)])),
            "0.125/0": dict(normal=assess([trial(0.62), trial()])),
            "0.25/0": dict(normal=assess([trial(), trial()])),
            "0.5/2": dict(normal=assess([trial(), trial()])),
        }
        r = robustness(metrics)["normal"]
        self.assertEqual(r["shift_mm"], 0.0)
        self.assertEqual(r["pitch_deg"], 1.0)


class SameMotion(TestCase):
    def test_surface_effect_is_scored_only_through_the_same_opening(self):
        from scripts.research.wedge_report import replay_depth

        # Two profiles separated by 0.2 mm. This motion crosses the area
        # criterion at 4 ms and grazes the floor elsewhere after 6 ms.
        a = np.array(
            [
                [0.0, 0.0, -4.7, 0.002, 6.0, 5.0],
                [0.0, 0.1, -4.8, 0.004, 8.0, 7.0],
                [0.0, 0.2, -5.4, 0.006, 9.0, 8.0],
            ]
        )
        fitted = Mount(Wedge(thickness=6))
        measured = Mount(Wedge(thickness=5.8))
        kept = a.copy()
        ref = replay_depth(a, fitted)
        candidate = replay_depth(a, measured)
        self.assertAlmostEqual(ref["peak_mm"], 0.45)
        self.assertAlmostEqual(candidate["peak_mm"], 0.65)
        self.assertAlmostEqual(ref["fixed_peak_mm"], 1.05)
        self.assertEqual(candidate["target_s"], ref["target_s"])
        self.assertEqual(candidate["target_s"], 0.004)
        np.testing.assert_array_equal(a, kept)

    def test_early_opening_can_hide_a_later_hit_or_a_missed_window(self):
        from scripts.research.wedge_report import robustness

        precise = trial(0.45)
        late = trial(0.49)
        late["end_peak_mm"] = 0.63
        displaced = trial(0.51)
        displaced.update(fixed_area_mm2=7.7, fixed_target_s=None)
        table = {
            "0/0": dict(normal=assess([precise])),
            "0.125/0": dict(normal=assess([precise, displaced])),
            "0.25/0": dict(normal=assess([precise, late])),
        }
        out = robustness(table)["normal"]
        self.assertEqual(out["shift_mm"], 0.25)
        self.assertEqual(out["finish_shift_mm"], 0.125)
        self.assertEqual(out["fixed_finish_shift_mm"], 0)
        self.assertEqual(table["0.125/0"]["normal"]["fixed_finish"], 1)
        self.assertEqual(table["0.25/0"]["normal"]["finish"], 1)


class ApproachGeometry(TestCase):
    def test_straight_approach_is_already_oblique_in_the_vertebral_frame(self):
        from scripts.research.wedge_report import approach

        a = approach(Wedge(thickness=8), 1)
        self.assertAlmostEqual(a["posterior_deg"], 29.205932247399414)
        self.assertEqual(a["tilt_deg"], 0)
        np.testing.assert_allclose(a["entry_xy_mm"], (0.0, 0.0))
        self.assertTrue(a["entry_in_window"])

    def test_fixed_inner_target_does_not_imply_a_fixed_outer_entry(self):
        from scripts.research.wedge_report import approach

        for side in (-1, 1):
            w = Wedge(thickness=8, inner_x_deg=-side * 20)
            a = approach(w, side)
            self.assertAlmostEqual(a["tilt_deg"], 20.0)
            self.assertGreater(a["posterior_deg"], 45.0)
            self.assertFalse(a["entry_in_window"])
            x = side * 8 * np.tan(np.deg2rad(20))
            np.testing.assert_allclose(a["entry_xy_mm"], (x, 0.0), atol=1e-12)
            self.assertAlmostEqual(a["entry_shift_xy_mm"], abs(x))
            self.assertAlmostEqual(np.linalg.norm(a["axis_rsp"]), 1.0)


class HeightReceipts(TestCase):
    def test_previously_accepted_approach_and_binary_verdict_are_both_checked(self):
        from scripts.research.wedge_study import _write, targets, extended_input

        j = Job("offset", "004-L4-R", "along", Wedge(net=2))
        r = Recorder(Mount(j.sample))
        r.append(
            np.array([[0, 0, -4.4], [0, 0, -4.6]]),
            np.array([0.002, 0.004]),
            np.array([0.20, 8.0]),
        )
        x = r.read()
        entry = {**r.finish(), "trace": fingerprint(x), "reason": "planned"}
        cfg = dict(job=asdict(j), seed=j.seed, physics=stamp())
        plan = dict(input=cfg, angle_deg=0.0, results=dict(along=entry))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "access").mkdir()
            from scripts.research.wedge_study import curve_path
            from scripts.research.wedge_access import STRUCTURES

            np.savez(curve_path(root, j), **{k: np.zeros((0, 3)) for k in STRUCTURES})
            _write(root, j, plan, dict(along=x))
            tail = dict(
                input=extended_input(cfg, j),
                angle_deg=0.0,
                parent="unrelated",
                results={
                    k: dict(entry, checks=[], wait_s=0.0, total_s=0.004, reset_mm=None)
                    for k in targets(j)
                },
            )

            def write():
                _write(root / "height", j, tail, {k: x for k in targets(j)})

            write()
            self.assertRaisesRegex(ValueError, "parent", audit, root, j)
            tail["parent"] = entry["trace"]
            write()
            out = audit(root, j)
            self.assertEqual(set(out["results"]), {"along"} | targets(j))
            self.assertTrue(out["results"]["anchor"]["monitor"])
            self.assertFalse(out["results"]["inspect02"]["monitor"])
            tail["results"]["inspect02"]["total_s"] = 7.0
            write()
            self.assertRaisesRegex(ValueError, "clock", audit, root, j)

    def test_archive_checks_same_direction_run_before_mixing_in_drift(self):
        from scripts.research import wedge_passes as wp
        from scripts.research.wedge_report import _pass_check

        job = Job("offset", "004-L4-L", "along", Wedge(net=2))
        trace = np.array(
            [
                [0.0, 0.0, -4.2, 1.0, 0.0, 0.0],
                [0.0, 0.0, -4.45, 2.0, 0.0, 0.0],
                [0.0, 0.0, -4.50, 3.0, 0.55, 0.55],
                [0.0, 0.0, -4.95, 4.0, 8.0, 8.0],
            ]
        )
        row = dict(
            drift_n_s=0.0,
            alarm_s=3.0,
            packet_s=3.0,
            pass_ratio=0.5,
            lift_early=False,
            reset_mm=wp.level(2) + (0.13 + 0.6 * (0.79 - 0.50)),
            reason="pass_drop",
            readings=[
                asdict(wp.Reading(i + 1, i + 0.5, f, 300))
                for i, f in enumerate([0.6, 0.10, 0.30])
            ],
        )
        _pass_check(row, "passes", trace, Mount(job.sample), job)
        self.assertAlmostEqual(row["decision_peak_mm"], 0.15)
        self.assertRaises(
            ValueError, _pass_check, row, "passes", trace[:2], Mount(job.sample), job
        )
        broken = dict(row, reset_mm=-2)
        self.assertRaises(
            ValueError, _pass_check, broken, "passes", trace, Mount(job.sample), job
        )

    def test_guard_checks_branch_before_and_after_the_decision(self):
        from scripts.research.wedge_report import verify_guard
        from pathlib import Path
        from tempfile import TemporaryDirectory

        arm = dict(
            lift_early=False,
            pass_ratio=0.32,
            readings=[],
            alarm_s=0.1,
            decision_peak_mm=0.45,
        )
        rows = dict(passes=arm, guard=dict(arm, lift_early=True))
        t = np.array([[0, 0, -4.0, 0.1, 1, 1], [0, 1, -5.0, 0.2, 2, 2]])
        u = t.copy()
        u[1, 2] += 2.0
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "r.npz"
            np.savez(raw, passes=t, guard=u)
            verify_guard(rows, raw)
            u[0, 2] += 1e-12
            np.savez(raw, passes=t, guard=u)
            self.assertRaisesRegex(ValueError, "prefixes", verify_guard, rows, raw)
            rows["guard"] = dict(arm, pass_ratio=0.30)
            self.assertRaisesRegex(ValueError, "observations", verify_guard, rows, raw)
            rows["guard"] = dict(arm, trace="other")
            self.assertRaisesRegex(ValueError, "motion", verify_guard, rows, raw)

    def test_drift_counts_first_pass_misses_false_alarms_and_invalid_reference(self):
        from scripts.research.wedge_report import force_summary
        from scripts.research.wedge_passes import Reading

        example = trial()

        def simulated(start, end):
            return dict(
                example,
                drift_n_s=-0.03,
                readings=[asdict(Reading(k, k - 0.5, 0.02, 300)) for k in (3, 5, 7)],
                first_s=start,
                alarm_s=end,
                packet_s=end,
            )

        rows = [
            simulated(6, 7),
            simulated(3.1, 7),
            simulated(7.2, 7),
            simulated(None, 7),
            simulated(3.2, None),
        ]
        d = force_summary(rows)
        self.assertEqual(
            [d[k] for k in ("on_pass", "late", "early", "missed", "nonpositive")],
            [1, 1, 2, 1, 5],
        )

    def test_charged_time_missed_alarm_and_silent_fallback(self):
        a, b, c = trial(), trial(), trial(0.71, 4)
        for x, t, cal in ((a, 0.0, None), (b, 5.4, 0.1), (c, 6.3, 0.5)):
            x.update(reset_mm=cal, total_s=t + x["elapsed_s"])
        result = assess([a, b, c])
        self.assertAlmostEqual(result["median_total_s"], 7.4)
        self.assertEqual(result["resets"], 2)
        self.assertEqual(result["joint"], 2)
        self.assertEqual(result["hit_short"], 1)
