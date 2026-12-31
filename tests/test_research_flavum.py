"""Mechanics checks for the pressurised tube and a hidden tensile link."""

import math
import unittest

import numpy as np

from drillbench.studio.flavum import (
    Experiment,
    Gauge,
    Pull,
    Tube,
    cable,
    fibre_response,
    inner_volume,
    pressure_matrix,
)


class Flavum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wall = Tube(1)

    def test_positive_closed_mesh_and_loaded_area(self):
        w = self.wall
        self.assertGreater(w.solid.base.volume.min(), 0)
        x = w.solid.points
        v, g = inner_volume(x, w.skin)
        # The faceted tube has exactly the area of its inner polygon times length.
        p = x[w.ring[-1, 0]]
        area = abs(np.cross(p, np.roll(p, 1, axis=0))[:, 1].sum()) / 2
        self.assertAlmostEqual(v, area * w.length_mm)
        self.assertAlmostEqual(np.linalg.norm(g.sum(axis=0)), 0, places=10)
        for width in (0.5, 1, 2):
            root = w.attachment(width)
            self.assertAlmostEqual(root.sum(), 1)
            self.assertGreaterEqual(root.min(), 0)
            self.assertLess(np.max(abs((root @ x)[:2])), 1e-12)
            self.assertFalse(root[w.ring[-1]].any())

    def test_pressure_and_link_are_conservative_at_finite_displacement(self):
        w = self.wall
        x = w.solid.points.copy()
        rng = np.random.default_rng(18)
        x += rng.normal(scale=0.005, size=x.shape)
        d = rng.normal(size=x.shape)
        eps = 1e-5
        v0, g0 = inner_volume(x - eps * d, w.skin)
        v1, g1 = inner_volume(x + eps * d, w.skin)
        _, g = inner_volume(x, w.skin)
        self.assertAlmostEqual((v1 - v0) / (2 * eps), np.sum(d * g), places=6)
        h = pressure_matrix(x, w.skin)
        np.testing.assert_allclose(
            (g1 - g0).ravel() / (2 * eps), h @ d.ravel(), atol=1e-8
        )
        r = np.array([0.0, 3.0, 5.0])
        a = d[0]
        u, f, k = cable(r, 5.0, 2.0)
        u0, f0, _ = cable(r - eps * a, 5.0, 2.0)
        u1, f1, _ = cable(r + eps * a, 5.0, 2.0)
        self.assertAlmostEqual((u1 - u0) / (2 * eps), a @ f)
        np.testing.assert_allclose((f1 - f0) / (2 * eps), k @ a, atol=1e-9)
        self.assertGreater(u, 0)
        self.assertTrue(all(not np.any(item) for item in cable(r, 6.0, 2.0)))

    def test_nominal_force_recovers_the_reinforced_uniaxial_curve(self):
        from drillbench.studio.dura_fibers import G0, ALPHA, Reinforced

        base = self.wall.solid.base
        axes = np.broadcast_to(np.eye(3)[:2], (len(base.cells), 2, 3))
        solid = Reinforced(base, axes, 0)
        for i in (0, 1):
            stretch = 1.08
            transverse = np.sqrt(
                (1 + base.mu / base.bulk * (1 - 1 / stretch)) / stretch
            )
            scale = np.full(3, transverse)
            scale[i] = stretch
            strain, stress = fibre_response(solid, base.points * scale)
            a = ALPHA[i]
            expected = 2 * G0[i] / a * (stretch ** (a - 1) - stretch ** (-a / 2 - 1))
            np.testing.assert_allclose(strain[:, i], stretch - 1, atol=2e-13)
            np.testing.assert_allclose(stress[:, i], expected, atol=1e-10)
            np.testing.assert_allclose(stress[:, 1 - i], 0.0, atol=1e-11)

    def test_preload_is_zeroed_before_the_fragment_moves(self):
        w = self.wall
        p = Pull()
        e = Experiment(w, p)
        self.assertGreater(
            e.baseline[e.landmarks[0], 2], w.solid.points[e.landmarks[0], 2]
        )
        initial = e.observe(e.baseline, 0)
        self.assertAlmostEqual(initial["tension_n"], 0.0)
        self.assertAlmostEqual(initial["lift_mm"], 0.0)
        self.assertEqual(initial["motion_px"], [0.0, 0.0])
        self.assertEqual(initial["in_frame"], [False, True])
        x = e.solve(0.1, e.baseline)
        r = e.observe(x, 0.1)
        self.assertGreater(r["tension_n"], 0.0)
        self.assertGreater(r["motion_px"][0], 0.0)
        self.assertEqual(r["apparent_px"], r["motion_px"][1])
        self.assertGreater(r["lift_mm"], 0.0)
        self.assertLess(r["residual_n"], 1e-8)
        self.assertGreater(r["min_j"], 0.0)
        # Pulling does work on the structure, including pressure and axial spring.
        energies = [e.energy(e.solve(s, x), s)[0] for s in (0.0999, 0.1001)]
        self.assertAlmostEqual(
            (energies[1] - energies[0]) / 0.0002, r["along_n"], places=7
        )

    def test_gauges_cover_the_same_physical_area(self):
        for n in (1, 2):
            w = self.wall if n == 1 else Tube(n)
            g = Gauge(w)
            self.assertEqual(g.areas.shape, (16, 16))
            np.testing.assert_allclose(g.areas, 0.25**2, atol=1e-12)
            self.assertAlmostEqual(g.areas.sum(), 16.0)


class Onset(unittest.TestCase):
    def test_first_crossing_includes_its_sampling_bracket(self):
        from scripts.research.flavum_study import crossing

        def frame(t, v):
            return dict(
                travel_mm=t,
                lift_mm=t / 2,
                tension_n=t / 10,
                apparent_px=v,
                stress_mpa=[0, t],
                strain=[0, t / 10],
            )

        trace = [frame(0.0, 0.0), frame(1.0, 2.0), frame(2.0, 0.0)]
        hit = crossing(trace, lambda row: row["apparent_px"], 1.0)
        self.assertEqual(hit["bracket_mm"], [0.0, 1.0])
        self.assertEqual(hit["travel_mm"], 0.5)
        self.assertEqual(hit["lift_mm"], 0.25)
        self.assertEqual(hit["wrist_noise_multiples"], 1.0)
        self.assertIsNone(crossing(trace, lambda row: row["apparent_px"], 3.0))
        self.assertIsNone(
            crossing(
                [frame(0.0, None), frame(1.0, None)],
                lambda row: row["apparent_px"],
                1.0,
            )
        )

    def test_reference_curve_keeps_the_sampling_interval_and_projected_flank(self):
        from pathlib import Path
        import json
        from scripts.research.flavum_study import signals, first_axis
        from drillbench.studio.flavum import STRESS_MPA, STRAIN

        result = json.loads(
            (
                Path(__file__).resolve().parents[1] / "benchmarks" / "flavum.json"
            ).read_text()
        )
        run = result["curve"]
        rows = run["trace"]
        for i, row in enumerate(rows):
            self.assertAlmostEqual(row["travel_mm"], i * result["step_mm"])
            self.assertEqual(row["in_frame"], [False, True])
            self.assertEqual(row["apparent_px"], row["motion_px"][1])
            self.assertAlmostEqual(np.linalg.norm(row["vector_n"]), row["tension_n"])
            self.assertGreater(row["min_j"], 0.0)
            self.assertLess(row["residual_n"], 1e-8)
        self.assertEqual(run["signals"], signals(rows))
        self.assertEqual(run["stress"], first_axis(rows, "stress_mpa", STRESS_MPA))
        self.assertEqual(run["strain"], first_axis(rows, "strain", STRAIN))
        self.assertLess(
            run["signals"]["pixel_2"]["travel_mm"],
            run["signals"]["noise_1"]["travel_mm"],
        )
        self.assertLess(rows[-2]["tension_n"], run["stop_n"])
        self.assertGreaterEqual(rows[-1]["tension_n"], run["stop_n"])


class FailureOrder(unittest.TestCase):
    def trace(self):
        return [
            dict(
                travel_mm=i / 10,
                lift_mm=i / 20,
                tension_n=i / 40,
                along_n=i / 40,
                apparent_px=i * 0.4,
                stress_mpa=[0, i / 4],
                strain=[0.0, 0.0],
            )
            for i in range(10)
        ]

    def test_no_credit_for_signals_after_a_link_break(self):
        from scripts.research.flavum_study import outcome

        row = outcome(self.trace(), 0.03)
        self.assertEqual(row["first"], "link")
        self.assertAlmostEqual(row["onset"]["wrist_noise_multiples"], 0.6)
        self.assertFalse(row["before"]["pixel_2"])
        self.assertFalse(row["before"]["force_100_20"])

    def test_root_before_strong_link_and_uncertain_same_interval(self):
        from scripts.research.flavum_study import outcome

        trace = self.trace()
        row = outcome(trace, 3.0)
        self.assertEqual(row["first"], "stress")
        self.assertEqual(row["onset"]["axis"], "hoop")
        self.assertTrue(row["before"]["pixel_2"])
        self.assertTrue(row["before"]["force_100_0"])
        self.assertEqual(outcome(trace, 0.21)["first"], "same_interval")
        self.assertEqual(outcome(trace[:4], 3.0)["first"], "unreached")
        trace[3]["strain"][0] = 0.4
        self.assertEqual(outcome(trace, 3.0)["first"], "strain")

    def test_a_threshold_in_the_last_sample_is_not_prior_notice(self):
        from scripts.research.flavum_study import outcome

        row = outcome(self.trace(), 0.12)
        self.assertFalse(row["before"]["pixel_2"])
        self.assertTrue(row["before"]["pixel_1"])

    def test_wrist_along_axis_at_fixed_pose_with_adverse_zero_bias(self):
        from scripts.research.flavum_study import readouts, force_limit

        self.assertAlmostEqual(force_limit(100, 0), 0.15 / math.sqrt(50))
        self.assertAlmostEqual(force_limit(1000, 20), 0.15 / math.sqrt(500) + 0.020)
        trace = self.trace()
        for r in trace:
            r["along_n"] = 0.01 * r["tension_n"]
        self.assertTrue(
            all(
                hit is None
                for key, hit in readouts(trace).items()
                if key.startswith("force_")
            )
        )

    def test_reaction_margin_uses_dural_lift_not_fragment_travel(self):
        from scripts.research.flavum_study import outcome

        data = outcome(self.trace(), 0.20)
        self.assertEqual(data["first"], "link")
        view = data["window"]["pixel_2"]
        self.assertAlmostEqual(view["margin_mm"], 0.4 - 0.25)
        self.assertAlmostEqual(view["speed_mm_s"], (0.4 - 0.25) / 0.30)
        wrist = data["window"]["force_1000_0"]
        self.assertAlmostEqual(wrist["speed_mm_s"], wrist["margin_mm"])
        self.assertIsNone(outcome(self.trace(), 0.03)["window"]["pixel_2"])

    def test_unreached_case_only_reports_a_lower_bound(self):
        from scripts.research.flavum_study import outcome

        record = outcome(self.trace()[:7], 3.0)
        self.assertEqual(record["first"], "unreached")
        self.assertIsNone(record["onset"])
        self.assertTrue(record["window"]["pixel_2"]["lower_bound"])


class PublishedComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pathlib import Path
        import json

        cls.result = json.loads(
            (
                Path(__file__).resolve().parents[1] / "benchmarks" / "flavum.json"
            ).read_text()
        )

    def test_real_sensor_cadence_and_original_reference_trace(self):
        from drillbench.studio.laminotomy import FORCE_SD_N, SAMPLES

        study = self.result
        self.assertEqual(study["noise_n"], FORCE_SD_N)
        self.assertEqual(100 / study["sample_period_ms"], SAMPLES)
        self.assertEqual(study["delays_s"]["pixel_2"], 0.3)
        self.assertEqual(study["delays_s"]["force_1000_0"], 1.0)
        base = study["curve"]["trace"]
        self.assertEqual(study["curves"][1]["trace"][: len(base)], base)
        self.assertEqual(
            study["low_head"]["pull"], dict(study["curve"]["pull"], head_cm=3.0)
        )

    def test_each_strength_stops_at_its_own_limit(self):
        from scripts.research.flavum_study import design, STRENGTHS_N
        from drillbench.studio.flavum import STRAIN, STRESS_MPA
        from dataclasses import asdict

        curves = self.result["curves"]
        self.assertEqual(len(curves), 12)
        for (n, pull), curve in zip(design(), curves, strict=True):
            self.assertEqual(curve["pull"], asdict(pull))
            self.assertEqual(curve["refinement"], n)
            self.assertEqual(curve["layer_mm"], 0.171 / n)
            self.assertEqual(curve["in_plane_mm"], 0.25 / n)
            trace = curve["trace"]
            for r in trace:
                theta = math.radians(pull.angle_deg)
                self.assertAlmostEqual(
                    r["along_n"],
                    np.dot(r["vector_n"], [0.0, math.sin(theta), math.cos(theta)]),
                )
                self.assertLess(r["residual_n"], 1e-8)
                self.assertGreater(r["min_j"], 0)
            for force, hit in zip(STRENGTHS_N, curve["assumptions"], strict=True):
                self.assertEqual(force, hit["strength_n"])
                idx = next(
                    (
                        i
                        for i, r in enumerate(trace)
                        if r["tension_n"] >= force
                        or np.any(STRESS_MPA <= r["stress_mpa"])
                        or np.any(STRAIN <= r["strain"])
                    ),
                    None,
                )
                if idx is None:
                    self.assertEqual(hit["first"], "unreached")
                    self.assertEqual(trace[-1]["travel_mm"], 8.0)
                else:
                    self.assertEqual(
                        hit["onset"]["bracket_mm"],
                        [trace[idx - 1]["travel_mm"], trace[idx]["travel_mm"]],
                    )
                    if hit["first"] == "link":
                        self.assertAlmostEqual(hit["onset"]["tension_n"], force)
                for key, delay in self.result["delays_s"].items():
                    span = hit["window"][key]
                    self.assertEqual(hit["before"][key], span is not None)
                    if span is not None:
                        self.assertEqual(span["lower_bound"], idx is None)
                        self.assertGreater(span["margin_mm"], 0)
                        self.assertGreaterEqual(span["bracket_margin_mm"], 0)
                        self.assertLessEqual(
                            span["bracket_margin_mm"], span["margin_mm"]
                        )
                        self.assertAlmostEqual(
                            span["margin_mm"], delay * span["speed_mm_s"]
                        )

    def test_recover_all_four_force_readouts_from_the_raw_signed_samples(self):
        study = self.result
        for curve in [*study["curves"], study["low_head"]]:
            rows = curve["trace"]
            f = np.array([r["along_n"] for r in rows])
            # Every prescribed trajectory in this table is monotonic near detection.
            for ms in (100, 1000):
                for bias in (0, 20):
                    target = (150 / math.sqrt(ms / 2) + bias) / 1000
                    h = curve["readouts"][f"force_{ms}_{bias}"]
                    j = np.flatnonzero(f >= target)[0]
                    self.assertAlmostEqual(h["along_n"], target)
                    self.assertEqual(
                        h["bracket_mm"],
                        [rows[j - 1]["travel_mm"], rows[j]["travel_mm"]],
                    )
