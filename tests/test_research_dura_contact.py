"""CPU checks for the unanchored part of the dural wall under a rigid burr."""

import math
import unittest

import numpy as np


class Wall(unittest.TestCase):
    def test_no_link_and_reaction_is_work_per_unit_advance(self):
        from drillbench.studio.dura_contact import Indent, RADIUS, contact_metrics

        body = Indent(1, 15.3)
        self.assertEqual(body.ball(0).bottom, body.crown[2])
        self.assertEqual(RADIUS, 1.65)
        self.assertEqual(contact_metrics(body, body.rest, 0)["area_mm2"], 0.0)
        # A contacting sliver within a single facet can be missed by all
        # quadrature sites. The geometric origin does not use that rule.
        sliver = contact_metrics(body, body.rest, 1e-8)
        self.assertGreater(sliver["area_mm2"], 0.0)
        self.assertGreater(sliver["overlap_mm"], 0.0)
        self.assertEqual(sliver["overlap_sample_mm"], 0.0)
        x = body.solve(0.1, body.rest)
        e, g, j = body.energy(x, 0.1)
        self.assertGreater(j, 0)
        self.assertLess(np.max(abs(g.ravel()[body.solid.free])), 1e-9)
        load = body.skin.contact(x, body.ball(0.1))
        delta = 1e-6
        plus = body.energy(x, 0.1 + delta)[0]
        minus = body.energy(x, 0.1 - delta)[0]
        self.assertAlmostEqual(
            (plus - minus) / (2 * delta), load.force_n[2], delta=1e-8
        )
        self.assertGreater(load.force_n[2], 0)
        self.assertGreater(e, body.energy(body.rest, 0)[0])
        self.assertEqual(body.skin.contact(x, body.ball(0)).energy_n_mm, 0)
        with self.assertRaises(ValueError):
            body.ball(float("nan"))

    def test_overlap_can_peak_inside_triangle_or_on_edge(self):
        from drillbench.studio.dura_contact import facet_contact

        triangle = np.array([[[-3.0, -2.0, 1.0], [3.0, -2.0, 1.0], [0.0, 4.0, 1.0]]])
        # No vertex touches. Radius sqrt(2) intersects a disk of radius one.
        for tri in (triangle, triangle[:, ::-1]):
            area, gap = facet_contact(tri, math.sqrt(2))
            self.assertAlmostEqual(area.item(), math.pi)
            self.assertAlmostEqual(gap.item(), math.sqrt(2) - 1)
        half = np.array([[[-2.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 3.0, 1.0]]])
        area, gap = facet_contact(half, math.sqrt(2))
        self.assertAlmostEqual(area.item(), math.pi / 2)
        self.assertAlmostEqual(gap.item(), math.sqrt(2) - 1)
        _, gap = facet_contact(half + [0.0, 0.5, 0.0], math.sqrt(2))
        self.assertAlmostEqual(gap.item(), math.sqrt(2) - math.sqrt(1.25))

    def test_patch_area_independent_of_splitting_and_projection_closest_vertex(self):
        from drillbench.studio.dura_contact import facet_contact

        square = np.array(
            [[-2.0, -2.0, 0.4], [2.0, -2.0, 0.4], [2.0, 2.0, 0.4], [-2.0, 2.0, 0.4]]
        )
        for ix in ([[0, 1, 2], [2, 3, 0]], [[1, 2, 3], [3, 0, 1]]):
            a, g = facet_contact(square[ix], 1.0)
            self.assertAlmostEqual(a.sum(), math.pi * 0.84)
            self.assertAlmostEqual(g.max(), 0.6)
        outer = np.array([[[0.4, 0.3, 0.5], [0.5, 0.3, 0.5], [0.4, 0.5, 0.5]]])
        a, g = facet_contact(outer, 1.0)
        self.assertAlmostEqual(a.item(), 0.01)
        self.assertAlmostEqual(g.item(), 1.0 - math.sqrt(0.5))
        a, g = facet_contact(outer, 0.6)
        self.assertEqual(a.item(), 0.0)
        self.assertEqual(g.item(), 0.0)

    def test_absent_signal_is_not_counted_at_last_pose(self):
        from scripts.research.dura_contact import threshold

        rows = [
            dict(depth_mm=d, reaction_n=[0.3, 0, f])
            for d, f in [(0, 0), (0.1, 0.02), (0.2, 0.03)]
        ]
        self.assertIsNone(threshold(rows, 1, 1)["depth_mm"])
        self.assertAlmostEqual(
            threshold(rows, 50, 3)["depth_mm"], 0.1 + (0.15 / math.sqrt(50) - 0.02) * 10
        )
        self.assertIsNone(threshold(rows, 50, 3, 20)["depth_mm"])


class RecordedIndentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path

        cls.record = json.loads(
            (
                Path(__file__).resolve().parents[1] / "benchmarks" / "dura-contact.json"
            ).read_text()
        )

    def test_equilibria_and_energy(self):
        from drillbench.studio.flavum import CM_WATER_MPA, Tube

        trials = self.record["trials"]
        self.assertEqual(
            [(t["refinement"], t["head_cm"]) for t in trials],
            [(1, 15.3), (2, 15.3), (2, 3.0)],
        )
        for trial in trials:
            self.assertEqual(trial["pressure_mpa"], trial["head_cm"] * CM_WATER_MPA)
            trace = trial["trace"]
            self.assertEqual(
                [r["depth_mm"] for r in trace], [j / 10 for j in range(31)]
            )
            self.assertEqual(trace[0]["normal_n"], 0.0)
            self.assertEqual(trace[0]["area_mm2"], 0.0)
            # Work of the descending sphere includes the change in -pV.
            force = np.array([r["reaction_n"][2] for r in trace])
            work = 0.05 * (sum(force[1:]) + sum(force[:-1]))
            u = trace[-1]["potential_nmm"] - trace[0]["potential_nmm"]
            self.assertAlmostEqual(work, trial["work_nmm"])
            self.assertGreater(work, 0.0)
            self.assertLess(abs(u - work) / work, 0.01)
            for row in trace:
                self.assertGreater(row["min_j"], 0.0)
                self.assertLess(row["residual_n"], 1e-9)
                self.assertLess(row["overlap_mm"], Tube.thickness_mm / 20)
                self.assertLessEqual(
                    row["overlap_sample_mm"], row["overlap_mm"] + 1e-12
                )
                self.assertLessEqual(
                    np.linalg.norm(row["reaction_n"]), row["normal_n"] + 1e-12
                )
                self.assertLessEqual(
                    row["normal_n"],
                    row["peak_mpa"] * row["area_quadrature_mm2"] + 1e-12,
                )
                if row["depth_mm"]:
                    self.assertGreater(row["area_mm2"], 0.0)

    def test_strength_ratios_and_sensor_brackets(self):
        from drillbench.studio.flavum import STRESS_MPA, STRAIN
        from drillbench.studio.laminotomy import FORCE_SD_N, SAMPLES

        self.assertEqual(self.record["noise_n"], FORCE_SD_N)
        self.assertEqual(self.record["period_ms"] * SAMPLES, 100)
        for t in self.record["trials"]:
            rows = t["trace"]
            for r in rows:
                np.testing.assert_allclose(
                    np.divide(r["stress_mpa"], STRESS_MPA), r["stress_fraction"]
                )
                np.testing.assert_allclose(
                    (np.array(r["stretch"]) - 1) / STRAIN, r["strain_fraction"]
                )
            f = np.array([r["reaction_n"][2] for r in rows])
            d = np.array([r["depth_mm"] for r in rows])
            for k, m in t["thresholds"].items():
                _, ms, _, sd, _, bias = k.split("_")
                criterion = (
                    int(sd) * FORCE_SD_N / math.sqrt(int(ms) / 2) + int(bias) / 1000
                )
                self.assertAlmostEqual(criterion, m["force_n"])
                which = np.flatnonzero(f >= criterion)
                if not len(which):
                    self.assertIsNone(m["depth_mm"])
                else:
                    i = which[0]
                    self.assertEqual(list(d[i - 1 : i + 1]), m["bracket_mm"])
                    self.assertAlmostEqual(np.interp(m["depth_mm"], d, f), criterion)
