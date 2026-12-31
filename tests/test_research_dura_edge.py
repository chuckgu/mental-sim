"""CPU tests for conditional exposure of a pressurized membrane to the burr."""

import math
import unittest

import numpy as np


class Edges(unittest.TestCase):
    def test_round_cap_polar_two_edges_and_spaced_flutes(self):
        from drillbench.studio.dura_edge import edge_length, RADIUS, meridians

        # A plane at distance h projects to a spherical cap of angle acos(h/R).
        for angle in (0.15, math.asin(0.25), 0.55):
            z = -RADIUS * math.cos(angle)
            v = np.array(
                [[-3.0, -3.0, z], [3.0, -3.0, z], [3.0, 3.0, z], [-3.0, 3.0, z]]
            )
            arc = meridians(v[[[0, 1, 2], [2, 3, 0]]], 128)
            turn = min(math.asin(0.25), angle)
            expected = RADIUS * (2 * turn + 8 * (math.cos(turn) - math.cos(angle)))
            self.assertAlmostEqual(edge_length(angle), expected)
            self.assertAlmostEqual(arc["total_mm"], expected)
            self.assertAlmostEqual(arc["one_mm"], RADIUS * angle)
            self.assertAlmostEqual(
                arc["area_mm2"], 2 * math.pi * RADIUS**2 * (1 - math.cos(angle))
            )

    def test_half_cap_does_not_count_opposite_side(self):
        from drillbench.studio.dura_edge import RADIUS, meridians

        angle = 0.35
        z = -RADIUS * math.cos(angle)
        patch = np.array([[[-3.0, 0, z], [3.0, 0, z], [0.0, 4.0, z]]])
        out = meridians(patch, 128)
        self.assertAlmostEqual(
            out["area_mm2"], math.pi * RADIUS**2 * (1 - math.cos(angle))
        )
        self.assertAlmostEqual(out["one_mm"], RADIUS * angle / 2)
        self.assertAlmostEqual(meridians(patch - [0, 0, 2], 128)["total_mm"], 0.0)

    def test_required_force_and_available_slip_units(self):
        from drillbench.studio.dura_edge import load_ratios

        r = load_ratios(0.25, 0.5)
        self.assertEqual(r["required_n"], [0.5, 2.5, 10.0])
        np.testing.assert_allclose(r["normal_ratio"], [0.5, 0.1, 0.025])
        np.testing.assert_allclose(r["slip_ratio"][1], [0.1, 0.02, 0.005])

    def test_sag_has_zero_load_limit_and_stiffer_axis_bows_less(self):
        from drillbench.studio.dura_edge import bow
        from drillbench.studio.flavum import Tube

        for axis in (0, 1):
            result = bow(0.8, 0.0, 0.0015, axis)
            self.assertEqual(result["static_mm"], 0.0)
            self.assertEqual(result["turn_mm"], 0.0)
        x = bow(1.0, 0.01, 0.0015, 0)
        y = bow(1.0, 0.01, 0.0015, 1)
        self.assertLess(x["static_mm"], y["static_mm"])
        for r in (x, y):
            self.assertLess(r["static_mm"], r["turn_mm"])
            self.assertLessEqual(r["turn_mm"], 2 * r["static_mm"])
            self.assertAlmostEqual(r["relative"], r["static_mm"] / Tube.thickness_mm)

    def test_sag_small_load_matches_linear_strip(self):
        from drillbench.studio.dura_edge import bow, WALL, Tube
        from drillbench.studio.dura_fibers import G0

        span = 0.9
        bending = 3 * G0[1] * WALL**3 / 12
        pre = 0.0015 * Tube.radius_mm
        reference = 4 * span**2 / (math.pi**3 * (pre + math.pi**2 * bending / span**2))
        self.assertAlmostEqual(
            bow(span, 1e-7, 0.0015, 1)["static_mm"] / 1.0e-7, reference, delta=1e-5
        )

    def test_pressing_does_not_create_a_fictitious_tip_velocity(self):
        from drillbench.studio.dura_edge import friction_scale

        self.assertEqual(friction_scale(1.0, 0.0, 0.1), 0.0)
        self.assertEqual(friction_scale(0.3, 1.0, 0.1, rpm=0), 0.0)
        self.assertAlmostEqual(friction_scale(0.01, 1.0, 1.0), 0.01 * 1e6 * 2 * math.pi)

    def test_bounds_cross_force_and_geometry_without_peak_pressure(self):
        from drillbench.studio.dura_edge import bounds

        a = dict(
            depth_mm=1.0,
            force_n=1.0,
            area_mm2=1.0,
            lever_mm=0.5,
            projected=dict(total_mm=2.0, one_mm=0.8),
        )
        b = dict(
            depth_mm=1.0,
            force_n=2.0,
            area_mm2=3.0,
            lever_mm=1.0,
            projected=dict(total_mm=6.0, one_mm=1.1),
        )
        span = bounds(a, b)
        self.assertAlmostEqual(span["low"]["all_edges"]["normal_ratio"][0], 1 / 6)
        self.assertAlmostEqual(span["high"]["all_edges"]["normal_ratio"][0], 1)
        self.assertAlmostEqual(
            span["high"]["flux_per_mu_w_m2"] / span["low"]["flux_per_mu_w_m2"], 12
        )
        self.assertEqual(bounds(b, a), span)
        with self.assertRaises(ValueError):
            bounds(a, dict(b, depth_mm=2.0))


class RecordedExposure(unittest.TestCase):
    """Recompute the comparisons from raw reactions, without using the reporter."""

    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "benchmarks"
        cls.record = json.loads((root / "dura-edge.json").read_text())
        cls.base = json.loads((root / "dura-contact.json").read_text())

    def test_original_trials_transfer_only_axial_reaction(self):
        self.assertEqual(self.record["base"], self.base["format"])
        by_head = {r["head_cm"]: r for r in self.record["free"]}
        for trial in self.base["trials"]:
            trace = {r["depth_mm"]: r for r in trial["trace"]}
            samples = by_head[trial["head_cm"]]["samples"][trial["refinement"] - 1]
            self.assertEqual(
                [r["depth_mm"] for r in samples], [0.2, 0.5, 1.0, 1.1, 2.0, 3.0]
            )
            for row in samples:
                base = trace[row["depth_mm"]]
                self.assertEqual(row["force_n"], base["reaction_n"][2])
                self.assertEqual(row["area_mm2"], base["area_mm2"])

    def test_envelope_covers_both_grids_and_all_crossed_inputs(self):
        from itertools import product

        rim = self.record["rim"]
        cases = [
            *self.record["free"],
            rim["unloaded_control"],
            dict(samples=[r["samples"] for r in rim["attached"]], ranges=rim["ranges"]),
        ]
        for case in cases:
            for span in case["ranges"]:
                d = span["depth_mm"]
                rows = [
                    next(r for r in leg if r["depth_mm"] == d)
                    for leg in case["samples"]
                ]
                forces, arms, areas = (
                    [q[k] for q in rows] for k in ("force_n", "lever_mm", "area_mm2")
                )
                q = [
                    f * math.tau * 1000 * arm * 1000 / area
                    for f, arm, area in product(forces, arms, areas)
                ]
                for kind, field in (("all_edges", "total_mm"), ("one_edge", "one_mm")):
                    lengths = [r["projected"][field] for r in rows]
                    for key, extreme in (("low", min), ("high", max)):
                        end = span[key]
                        self.assertAlmostEqual(end["flux_per_mu_w_m2"] / extreme(q), 1)
                        for i, g in enumerate((1.0, 5.0, 20.0)):
                            factors = [
                                force / (g * size)
                                for force, size in product(forces, lengths)
                            ]
                            self.assertAlmostEqual(
                                end[kind]["normal_ratio"][i], extreme(factors)
                            )
                            for j, mu in enumerate((0.05, 0.2)):
                                self.assertAlmostEqual(
                                    end[kind]["slip_ratio"][j][i], mu * extreme(factors)
                                )
                        self.assertAlmostEqual(
                            end[kind]["pull_fraction"][1][1],
                            0.2 * end["force_n"] / (0.171 * end[field] * 2.21),
                        )

    def test_first_local_limit_brackets_are_not_propagated(self):
        for run in self.record["rim"]["attached"]:
            first = run["first"]
            rows = run["trace"]
            self.assertEqual(
                first["depth_bracket_mm"], [r["depth_mm"] for r in rows[-2:]]
            )
            for row in rows[:-1]:
                self.assertLess(
                    max(*row["stress_fraction"], *row["strain_fraction"]), 1
                )
            self.assertGreaterEqual(rows[-1]["stress_fraction"][0], 1.0)
            self.assertLess(first["last_gauge_ratio"], 1)
            self.assertLess(
                max(r["depth_mm"] for r in self.record["rim"]["ranges"]),
                first["depth_mm"],
            )

    def test_no_tissue_or_clearance_does_not_imply_a_finite_cut_load(self):
        cases = {r["gap_mm"]: r for r in self.record["pinch"]["cases"]}
        for gap in (0.171, 0.2):
            self.assertIsNone(cases[gap]["initial"])
            self.assertIsNone(cases[gap]["deformed"])
        self.assertIsNone(cases[0.15]["deformed"])
        for force, row in enumerate(cases[0.1]["initial"], 1):
            self.assertAlmostEqual(
                row["low"]["slip_ratio"][1][0],
                0.2 * force / (1.65 * math.acos(1 - 0.071 / 1.65)),
            )
            self.assertEqual(row["low"], row["high"])

    def test_endpoint_disagreement_is_saved_instead_of_averaged(self):
        from drillbench.studio.dura_rub import resistance

        disagreements = set()
        rim = self.record["rim"]
        for group, case in enumerate(
            [*self.record["free"], rim["unloaded_control"], rim]
        ):
            for span in case["ranges"]:
                for item in span["rub"]:
                    h, back = item["h"], item["held_back"]
                    for bound, t in zip(("low", "high"), item["time_s"], strict=True):
                        flux = (
                            span[bound]["flux_per_mu_w_m2"] * item["share"] * item["mu"]
                        )
                        crosses = flux > 18 * h + back * 6 * 0.44 / 0.000171
                        self.assertEqual(t is not None, crosses)
                        if crosses:
                            self.assertAlmostEqual(
                                (flux - 12 * h) * resistance(t, h, back), 6.0, places=6
                            )
                    if (
                        item["time_s"][0] is None
                        and item["time_s"][1] is not None
                        and h == 3103
                        and item["mu"] == 0.2
                        and item["share"] == 1
                        and not back
                    ):
                        disagreements.add((group, span["depth_mm"]))
        self.assertEqual(disagreements, {(2, 1.0), (2, 2.0), (3, 0.5)})
