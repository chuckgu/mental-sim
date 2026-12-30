"""Independent 25 °C boundary reference with electrical field refresh."""

from unittest import TestCase
import numpy as np


class Cooling(TestCase):
    def test_single_free_face_analytic_decay(self):
        from scripts.research.rf_reference import Bath
        from drillbench.studio.rf_media import Tissue as T, PROPERTIES

        labels = np.array([[[T.LIGAMENT, 0]]])
        h = 0.25
        dt = 0.001
        solid = Bath(labels, h, dt)
        for _ in range(50):
            solid.step(np.zeros_like(labels, float))
        p = PROPERTIES[T.LIGAMENT]
        ratio = 2.0 * h * 0.001 * p.conductivity * dt / (p.capacity_j_mm3_k * h**3)
        self.assertAlmostEqual(
            solid.temp[0, 0, 0], 25.0 + 12 * (1 - ratio) ** 50, places=10
        )
        self.assertAlmostEqual(solid.temp[0, 0, 1], 25.0)
        self.assertLess(solid.error, 1e-10)

    def test_no_reuse_of_water_after_boiling(self):
        from scripts.research.rf_reference import Bath
        from drillbench.studio.rf_media import Tissue as T, PROPERTIES
        from drillbench.studio.rf_domain import reserve

        h = 0.2
        dt = 0.001
        z = np.array([[[T.LIGAMENT]]])
        s = Bath(z, h, dt)
        c = PROPERTIES[T.LIGAMENT].capacity_j_mm3_k * h**3
        remaining = reserve(z, h).item()
        s.step(np.full_like(z, (63 * c + remaining / 2) / dt, float))
        self.assertFalse(s.dry.item())
        self.assertAlmostEqual(s.vapor.sum(), remaining / 2)
        self.assertAlmostEqual(s.temp.item(), 100.0)
        s.step(np.full_like(z, (remaining / 2 + 2 * c) / dt, float))
        self.assertTrue(s.dry.item())
        self.assertAlmostEqual(s.vapor.sum(), remaining)
        self.assertAlmostEqual(s.temp.item(), 102.0)
        s.step(np.full_like(z, 2 * c / dt, float))
        self.assertAlmostEqual(s.temp.item(), 104.0)
        self.assertAlmostEqual(s.vapor.sum(), remaining)
        self.assertLess(s.error, 1e-10)

    def test_liquid_has_no_fictitious_vapor_in_this_boundary_condition(self):
        from scripts.research.rf_reference import Bath
        from drillbench.studio.rf_media import Tissue as T

        z = np.full((6, 6, 6), T.LIGAMENT)
        z[1] = 0
        q = Bath(z, 1 / 6, 0.0005)
        a = np.zeros_like(z, float)
        a[1] = 20 / 36
        for _ in range(2):
            q.step(a)
        self.assertEqual(q.tissue_j, 0)
        self.assertEqual(q.vapor.sum(), 0)
        self.assertAlmostEqual(q.removed_source_j, 0.02)
        self.assertLess(q.error, 1e-12)

    def test_trigger_thresholds_cannot_pass_with_missing_data(self):
        from scripts.research.rf_reference import targets, validate

        q = targets()
        self.assertEqual(len(q), 10)
        self.assertEqual(sum(x is not None for _, x in q.values()), 4)
        with self.assertRaises(ValueError):
            validate([])

    def test_published_geometry_gates_and_energy_are_recomputable(self):
        from pathlib import Path
        import json
        from scripts.research.rf_reference import design, validate

        data = json.loads(
            (Path(__file__).parents[1] / "benchmarks/rf-bath.json").read_text()
        )
        self.assertEqual(data["schema"], "drillbench.rf-bath/1")
        rows = data["rows"]
        self.assertEqual(len(rows), 33)
        self.assertEqual(data["comparison"], validate(rows))
        self.assertTrue(all(r["passed"] for r in data["comparison"]))
        for spec, r in zip(design(), rows, strict=True):
            self.assertEqual(r["n"], spec["n"])
            self.assertEqual(r["shape"], spec["shape"])
            self.assertEqual(r["closure_mm"], spec["closure"])
            self.assertEqual(r["extent"], spec.get("extent", "reference"))
            self.assertEqual(r["duration_s"], spec["seconds"])
            p = r["initial"]
            self.assertAlmostEqual(p["saline"] + p["csf"] + p["tissue"], 1, places=12)
            self.assertLessEqual(r["electrical_error"], 1e-7)
            q = r["pulse"]
            if not r["duration_s"]:
                self.assertIsNone(q)
            else:
                self.assertLessEqual(q["heat_error"], 1e-6)
                self.assertLessEqual(q["max_spent"], 1.0)
                self.assertAlmostEqual(
                    q["tissue_j"] + q["unheated_liquid_source_j"],
                    20 * r["duration_s"],
                    places=8,
                )
                self.assertGreaterEqual(r["refreshes"], round(r["duration_s"] / 0.020))
