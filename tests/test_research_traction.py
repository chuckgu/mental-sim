"""Small-strain checks for a pressure disk, independent of the VBD runner."""

from unittest import TestCase
import numpy as np


class Disk(TestCase):
    def test_free_surface_displacement_units_and_pressure_linearity(self):
        from scripts.research.traction import half_space_mm
        from scripts.research.indentation import Elastic

        self.assertAlmostEqual(half_space_mm(0.7, 1.0, Elastic()), 0.011165)
        self.assertAlmostEqual(half_space_mm(0.7, 2.0, Elastic(kpa=200)), 0.011165)
        self.assertAlmostEqual(half_space_mm(1.4, 2.0, Elastic(kpa=200)), 2 * 0.011165)
        self.assertRaises(ValueError, half_space_mm, -1.0, 1.0, Elastic())

    def test_graded_grid_has_correct_volume_symmetric_load_and_fixed_base(self):
        from scripts.research.traction import slab
        from scripts.research.indentation import Support, Elastic

        for n in (3, 5):
            mesh, foot = slab(n)
            s = Support(mesh.points_mm * 1.0e-3, mesh.cells, mesh.fixed, Elastic())
            self.assertAlmostEqual(s.det.sum() / 6.0, 16.8**2 * 8.4 * 1.0e-9, places=15)
            self.assertTrue(np.all(mesh.points_mm[mesh.fixed, 2] == -8.4))
            self.assertAlmostEqual(foot.weights.sum(), 1.0, places=12)
            self.assertAlmostEqual(foot.area_mm2, np.pi * 0.7**2)
            self.assertTrue((foot.weights[mesh.fixed] == 0).all())
            np.testing.assert_allclose(foot.weights @ mesh.points_mm, 0.0, atol=1.0e-12)
            self.assertAlmostEqual(foot.rise(mesh.points_mm), 0.0)
            moved = mesh.points_mm.copy()
            moved[:, 2] += 0.1
            self.assertAlmostEqual(foot.rise(moved), 0.1)

    def test_transfer_ignores_auxiliary_inner_wall(self):
        from scripts.research.traction import footprint
        from scripts.research.tissue_mesh import volume
        from drillbench.studio.mouth_patch import above
        from drillbench.studio.tissue_fixture import specimen

        for tissue in (specimen("dura"), specimen("nerve")):
            mesh = volume(tissue)
            f = footprint(above(tissue), len(mesh.points_mm))
            self.assertTrue((f.weights[len(tissue.rest) :] == 0.0).all())
            self.assertAlmostEqual(f.weights.sum(), 1.0)
            self.assertAlmostEqual(f.rise(mesh.points_mm), 0.0)
            self.assertTrue(f.area_mm2 <= np.pi * 0.7**2 + 1.0e-12)

    def test_force_failures_remain_observable_in_the_readout(self):
        from scripts.research.traction_results import check_record

        r = dict(
            predictor="velocity",
            dt_ms=2.0,
            duration_ms=300.0,
            applied_mn=0.25,
            mean_support_mn=0.24,
            sd_support_mn=0.0,
            mean_lift_mm=0.08,
            mean_rim_mm=0.07,
            area_mm2=1.0,
            pressure_kpa=0.25,
            balanced=True,
        )
        h = np.zeros((151, 5))
        h[:, 0] = 0.25 * np.minimum(np.arange(151) / 50.0, 1.0)
        h[:, 1:4] = [0.24, 0.08, 0.07]
        check_record(r, h, 0.25, 1.0, 2.0, "velocity")
        h[:, 1] = 0.01
        self.assertRaises(ValueError, check_record, r, h, 0.25, 1.0, 2.0, "velocity")
        r.update(mean_support_mn=0.01, balanced=False)
        check_record(r, h, 0.25, 1.0, 2.0, "velocity")
        self.assertRaises(ValueError, check_record, r, h, 0.25, 1.0, 2.0, "free")

    def test_compare_at_the_same_time_before_waiting_for_equilibrium(self):
        from scripts.research.traction_results import matched_window

        for dt in (1, 2):
            t = np.arange(0, 1101, dt)
            h = np.column_stack([t * 0 + 1.0, t, t + 1, t, t])
            win = matched_window(h, dt)
            self.assertAlmostEqual(win["support_mn"], (800 + dt) / 2)
            self.assertAlmostEqual(win["lift_mm"], (800 + dt) / 2 + 1)
            self.assertAlmostEqual(
                win["support_sd_mn"], t[(300 < t) & (t <= 500)].std()
            )
            self.assertRaises(ValueError, matched_window, h[t < 500], dt)

    def test_archived_contacts_keep_failed_predictors_and_independent_roots(self):
        import json
        from pathlib import Path
        from scripts.research.traction import loads

        path = Path(__file__).resolve().parents[1] / "benchmarks" / "traction.json"
        records = json.loads(path.read_text())
        self.assertEqual(records["schema"], "drillbench.traction/1")
        rows = records["cases"]
        self.assertEqual(len(rows), 20)
        self.assertEqual(
            [(r["name"], r["applied_mn"]) for r in rows if "projected" in r],
            [(k, x) for k, vals in loads().items() for x in vals],
        )
        self.assertEqual(
            [r["name"] for r in rows if "unmodified" in r],
            ["slab3", "nerve", "nerve", "nerve"],
        )
        for row in rows:
            ref = row["static"]
            self.assertLessEqual(ref["residual_n"], 1e-10)
            self.assertAlmostEqual(-ref["support_mn"], row["applied_mn"], delta=1.0e-5)
            self.assertGreater(ref["min_j"], 0.0)
            for key in ("vbd", "half_dt", "unmodified"):
                if key not in row:
                    continue
                v = row[key]
                self.assertAlmostEqual(
                    v["pressure_kpa"] * v["area_mm2"], row["applied_mn"]
                )
                self.assertEqual(v["balanced"], key != "unmodified")
                if key != "unmodified":
                    self.assertLess(abs(v["mean_lift_mm"] / ref["lift_mm"] - 1), 0.005)
                elif row["name"] == "nerve":
                    self.assertAlmostEqual(
                        v["at_500ms"]["support_mn"], v["mean_support_mn"]
                    )
                    self.assertLess(
                        row["vbd"]["at_500ms"]["support_mn"], v["mean_support_mn"]
                    )
