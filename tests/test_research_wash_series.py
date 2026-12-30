"""Scheduling variation is paired. It is not a population of patient cases."""

from collections import defaultdict
from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.research.wash_series import Case, design, stats, checkpoint, check, timing
from drillbench.studio.lavage import ACCESS_CHOICES as CHOICES


class TimingSeries(unittest.TestCase):
    def test_all_positions_and_both_paths_have_ten_clock_phases(self):
        grid = defaultdict(list)
        for k in design("controls"):
            grid[(k.path, k.n, k.choice, k.withdraw)].append(k)
        self.assertEqual(len(grid), 2 * len(CHOICES) * 2)
        for cells in grid.values():
            r = [timing(k) for k in cells]
            self.assertEqual(
                sorted(x.offset_s for x in r), [i / 1000 for i in range(10)]
            )
            self.assertTrue(
                all(x.inertia and x.convection and x.step_s == 0.001 for x in r)
            )
            self.assertTrue(all(x.flow_s == 0.01 for x in r))

    def test_grid_is_paired_lift_only_and_never_expanded(self):
        items = list(design("grid"))
        self.assertEqual(len(set(items)), 30)
        self.assertEqual({k.phase for k in items}, {0, 3, 6})
        controls = set(design("controls"))
        self.assertEqual(len(controls), 200)
        for x in items:
            self.assertEqual(x.n, 6)
            self.assertTrue(x.withdraw)
            self.assertIn(replace(x, n=3), controls)
            self.assertEqual(timing(x).max_extinction_mm2, 0.0086)
            self.assertEqual(timing(x), replace(timing(replace(x, n=3)), pitch=1 / 6))

    def test_added_clocks_use_only_the_two_half_sample_measurements(self):
        from scripts.research.wash_series import additions

        a = Case("sweep", 3, "portal", 0)
        b = replace(a, withdraw=False)
        c = replace(a, path="narrow")
        r = dict(
            mean_transmission=0.5,
            half_mean_transmission=0.5,
            end_floor_visible=0.55,
            half_end_floor_visible=0.55,
        )
        r.update({k + "_q1": v for k, v in r.items()})
        rows = {k: r.copy() for k in design("controls")}
        for k in range(10):
            rows[replace(a, phase=k)]["half_mean_transmission"] = 0.521
            rows[replace(c, phase=k)]["half_end_floor_visible_q1"] = 0.529
            rows[replace(b, phase=k)].update(
                half_mean_transmission=0.52,
                aspirated=0.99999,
                half_end_floor_visible=0.48 if k % 2 else 0.62,
                recovery_s=None,
                failure="tool_collision",
            )
        extra = set(additions(rows))
        self.assertEqual(
            extra, {replace(case, phase=k) for k in range(10, 20) for case in (a, c)}
        )
        self.assertEqual(
            {timing(x).offset_s for x in extra}, {(i + 0.5) / 1000 for i in range(10)}
        )
        for x in extra:
            rows[x] = r
        self.assertEqual(set(additions(rows)), extra)
        with self.assertRaises(ValueError):
            additions({k: v for k, v in rows.items() if k != a})

    def test_fine_timing_refines_all_three_clocks(self):
        for x in design("time"):
            c = timing(x)
            b = timing(replace(x, half=False))
            self.assertEqual(c.step_s * 2, b.step_s)
            self.assertEqual(c.flow_s * 2, b.flow_s)
            self.assertEqual(c.coupling_s * 2, b.coupling_s)
            self.assertEqual(c.offset_s * 2, b.offset_s)
            self.assertTrue(x.withdraw)
            self.assertEqual(c.pitch, b.pitch)

    def test_censoring_and_between_phase_sample_sd(self):
        self.assertEqual(stats([None] * 10), dict(n=0, mean=None, sd=None))
        self.assertEqual(stats([None, 2.0]), dict(n=1, mean=2.0, sd=None))
        self.assertEqual(stats([1, 3, None]), dict(n=2, mean=2.0, sd=math.sqrt(2)))
        self.assertAlmostEqual(stats([0.1] * 10)["sd"], 0)

    def test_issue_conditional_on_policy_does_not_contaminate_pairs(self):
        a = Case("sweep", 3, "none", 1)
        b = replace(a, withdraw=False)
        r = {a: dict(prefix="abc"), b: dict(prefix="abc")}
        check("controls", r)
        with self.assertRaisesRegex(RuntimeError, "history"):
            check("controls", {**r, b: dict(prefix="def")})
        with self.assertRaisesRegex(RuntimeError, "pair"):
            check("controls", {a: r[a]})
        with TemporaryDirectory() as d:
            path = Path(d)
            v = checkpoint(path, "A", a, lambda: dict(prefix="abc"))
            self.assertEqual(checkpoint(path, "A", a, lambda: self.fail()), v)
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                checkpoint(path, "B", a, lambda: self.fail())


class Summaries(unittest.TestCase):
    def test_recovery_never_treats_a_collision_or_censored_run_as_a_quick_success(self):
        from scripts.research.wash_series import recovery

        r = recovery([2.0, None, 0.5, 1.0, None, 1.25, 2.5, 0.45])
        self.assertEqual((r["recovered"], r["attempts"]), (6, 8))
        self.assertEqual(r["median_s"], 1.625)
        self.assertEqual(r["minimum_s"], 0.45)
        self.assertIsNone(r["maximum_s"])
        r = recovery([None] * 4 + [0, 0.2, 1, 3])
        self.assertIsNone(r["median_s"])
        self.assertEqual(r["median_lower_bound_s"], 3.0)
        self.assertIsNone(recovery([1] * 3 + [None] * 5)["median_s"])
        self.assertEqual(recovery([1.0, 3.0, 2.0])["maximum_s"], 3)
        self.assertIsNone(recovery([None] * 8)["minimum_s"])
        for err in ([-1.0], [math.nan], [], [math.inf]):
            with self.assertRaises(ValueError):
                recovery(err)

    def test_signed_mean_gate_and_individual_noise(self):
        from scripts.research.wash_series import optics

        a = [0.6] * 8
        half = [0.71, 0.49] * 4
        r = optics(a, half)
        self.assertAlmostEqual(r["delta_pp"]["mean"], 0)
        self.assertGreater(r["delta_pp"]["sd"], 10)
        self.assertAlmostEqual(r["max_abs_pp"], 11)
        self.assertTrue(r["within"])
        self.assertFalse(optics(a, [0.63] * 8)["within"])
        self.assertFalse(optics(a[:7], a[:7])["within"])
        self.assertFalse(optics([None] + a[1:], a)["within"])
        self.assertTrue(optics(a, [0.62] * 8)["within"])


class Branch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drillbench.studio.wet import irrigate, Experiment

        cls.tape = irrigate(Experiment(width=0.0), capture=False)

    def test_half_pairs_redraw_across_interleaved_clocks(self):
        from drillbench.studio.lavage import Lavage
        from drillbench.studio.visibility import SEED

        case = Case("narrow", 3, "inside", 0)
        for k in (0, 1, 9, 10, 11, 19):
            r = timing(replace(case, phase=k))
            sim = Lavage(self.tape, resolution=r, device="cpu")
            self.assertEqual(sim.half_seed, SEED + k)

    def test_clone_is_isolated_and_retains_all_histories(self):
        from scripts.research.wash_branch import branch
        from drillbench.studio.lavage import (
            Lavage,
            DEFAULT_ACCESS,
            controller,
            _measurement,
        )
        import numpy as np

        cfg = replace(DEFAULT_ACCESS, offset_s=0.003)
        src = Lavage(self.tape, resolution=cfg)
        for _ in range(4):
            src.step(controller("beside")(src.observe()))
        saved = branch(src, self.tape)
        self.assertIsNot(saved.motion.tool, src.motion.tool)
        self.assertEqual(saved.observe(), src.observe())
        self.assertEqual(src.bath.packing.report(), saved.bath.packing.report())
        for _ in range(2):
            old = saved.observe()
            src.step(controller("late")(src.observe()))
            self.assertEqual(old, saved.observe())
            saved.step(controller("late")(saved.observe()))
            for obj in (src, saved):
                self.assertIsNotNone(obj.motion.stock)
            self.assertEqual(src.observe(), saved.observe())
            a, b = (x.bath for x in (src, saved))
            np.testing.assert_array_equal(a.fluid.face.numpy(), b.fluid.face.numpy())
            np.testing.assert_array_equal(
                a.fluid.previous_phi.numpy(), b.fluid.previous_phi.numpy()
            )
            np.testing.assert_array_equal(
                a.cloud.position.numpy(), b.cloud.position.numpy()
            )
            self.assertEqual(
                _measurement(src, a.state()), _measurement(saved, b.state())
            )
        self.assertEqual(src.bath.packing.report(), saved.bath.packing.report())
        with self.assertRaisesRegex(ValueError, "mechanical"):
            branch(src, replace(self.tape, ends=self.tape.ends + 1))


class ReadBack(unittest.TestCase):
    def test_only_the_visibility_cutoff_changes_with_no_solver_or_viewer(self):
        from scripts.research.wash_recovery import from_trace

        row = dict(
            cleared_s=1.0,
            failure=None,
            floor_rays=12,
            samples_10hz=[
                dict(time_s=k / 10, floor_visible=v, floor_visible_q1=0.95)
                for k, v in enumerate([1.0] * 10 + [0.85, 0.73, 0.84, 0.9, 0.95, 0.99])
            ],
        )
        self.assertIsNone(from_trace(row, 0.90))
        self.assertAlmostEqual(from_trace(row, 0.80), 0.20)
        self.assertEqual(from_trace(row, 0.90, q=1), 0.0)
        for bad in (
            dict(failure="tool_collision"),
            dict(floor_rays=0),
            dict(cleared_s=None),
        ):
            self.assertIsNone(from_trace({**row, **bad}, 0.80))
        for bad in (1.1, -0.1, 0, math.nan):
            with self.assertRaises(ValueError):
                from_trace(row, bad)

    def test_replay_audit_rejects_changed_measures_and_missing_ticks(self):
        from scripts.research.wash_recovery import check_samples
        from scripts.research.wash_runner import digest

        samples = [
            dict(
                time_s=k / 10,
                mouth_mm=None,
                transmission_q1=1.0,
                transmission=1.0,
                floor_visible_q1=0.96,
                floor_visible=0.87,
                floor_cover=0.0,
                half_floor_visible=0.86,
                half_floor_visible_q1=0.97,
                mineral_mm3=dict(aspirated=0, deposited=0.5),
                marrow_mm3=dict(aspirated=0, deposited=0),
            )
            for k in range(6)
        ]
        row = dict(
            samples_10hz=samples,
            series_digest=digest(samples),
            time_s=0.5,
            cleared_s=0.1,
            off_s=0.0,
            failure=None,
            floor_rays=8,
        )
        for prefix in ("", "half_"):
            for k in ("after_clear_s", "recovery_s"):
                row[prefix + k] = None
                row[prefix + k + "_q1"] = 0.1 if k == "recovery_s" else 0.0
        check_samples(row)
        with self.assertRaisesRegex(ValueError, "recovery"):
            check_samples({**row, "recovery_s": 0.0})
        samples.pop(2)
        with self.assertRaisesRegex(ValueError, "series"):
            check_samples(row)
        with self.assertRaisesRegex(ValueError, "clock"):
            check_samples({**row, "series_digest": digest(samples)})


class PairedInventory(unittest.TestCase):
    def test_retest_exactly_once_and_keep_phase_before_and_after(self):
        from scripts.research.wash_series import GATES, layout, additions

        # One gate goes from 3 pp to 1.5 pp. Another stays above 2 pp.
        def row(c):
            r = dict(
                max_flow_relative=1.0e-10,
                max_material_relative=1.0e-10,
                end_floor_open=1.0,
                active_s=0.0,
                travel_mm=0.0,
                occluded_s=0.0,
                contact_s=0.0,
                contacts=0,
                end_floor_haze=0.02,
                end_floor_cover=0.05,
                floor_mm3=0.2,
                aspirated=0.1,
                mineral_on_tool_mm3=0.0,
                corrections=0.3,
                max_roof_mm3=0.2,
                roof_mm3=0.1,
                wall_s=8.0,
                wall_per_sim_s=0.5,
                prefix="123",
                failure=None,
                water_ml=dict(relative=1.0e-11, aspirated=4.0),
                mineral_mm3=dict(aspirated=0.4),
                marrow_mm3=dict(aspirated=0.2),
            )
            for key in (*GATES, "cut_transmission", "cut_transmission_q1"):
                r[key] = r["half_" + key] = 0.5
            for profile in ("", "half_"):
                for q in ("", "_q1"):
                    for field in ("after_clear_s", "recovery_s"):
                        r[profile + field + q] = None
            if c.path == "narrow" and c.choice == "none":
                if c.phase < 10 or c.withdraw:
                    r["half_end_floor_visible_q1"] = 0.53
            return r

        data = {c: row(c) for c in design("controls")}
        extra = additions(data)
        self.assertEqual(len(extra), 20)
        with self.assertRaisesRegex(ValueError, "unplanned"):
            layout("controls", data)
        data.update({c: row(c) for c in extra})
        result = layout("controls", data)
        self.assertEqual(result["attempts"], 220)
        self.assertEqual(result["warnings"], 1)
        retested = [c for c in result["cells"] if c["repeated"]]
        self.assertEqual(len(retested), 2)
        for cell in retested:
            self.assertAlmostEqual(
                cell["first_pass"]["end_floor_visible_q1"]["delta_pp"]["mean"], 3.0
            )
            s = cell["stats"]
            self.assertAlmostEqual(
                s["end_floor_visible_q1"]["delta_pp"]["mean"],
                3.0 if cell["withdraw"] else 1.5,
            )
            self.assertEqual(s["sampling_warning"], cell["withdraw"])
            self.assertEqual(s["recovery_s_q1"]["attempts"], 20)
            self.assertEqual(len(set(cell["offset_us"])), 20)
        data[replace(extra[0], phase=20)] = row(extra[0])
        with self.assertRaises(ValueError):
            layout("controls", data)
        fine = layout("grid", {c: row(c) for c in design("grid")})
        self.assertEqual(fine["attempts"], 30)
        self.assertEqual(fine["extra_attempts"], 0)
        self.assertTrue(all(c["stats"]["sampling_warning"] for c in fine["cells"]))
