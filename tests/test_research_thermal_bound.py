"""Independent monotone subdomain check, with finite quantities in mm and s."""

import math
from unittest import TestCase
import numpy as np


class Bound(TestCase):
    def test_single_cell_maximal_cooling_and_cap_energy(self):
        from scripts.research.thermal_bound import ColdBath
        from drillbench.studio.thermometry import PROPERTIES, Tissue as T

        z = np.full((1, 1, 1), T.FAT)
        h = 0.25
        dt = 0.001
        bath = ColdBath(z, h, dt)
        p = PROPERTIES[T.FAT]
        capacity = p.capacity_j_mm3_k * h**3
        leak = 12.0 * p.conductivity * 0.001 * h
        n = 10
        q = bath.run(np.zeros_like(z, float), n)
        self.assertAlmostEqual(
            q.temperature.item(),
            25.0 + 12.0 * (1.0 - leak * dt / capacity) ** n,
            places=12,
        )
        self.assertAlmostEqual(q.vapor_j, 0.0)
        self.assertAlmostEqual(q.cooling_j, (37.0 - q.temperature.item()) * capacity)
        cap = bath.run(np.ones_like(z, float) * 200.0, 1)
        self.assertAlmostEqual(cap.temperature.item(), 100.0)
        self.assertAlmostEqual(
            cap.vapor_j, 200 * dt - capacity * 63.0 - dt * leak * 12.0
        )
        self.assertLess(cap.error, 1.0e-13)
        self.assertRaises(ValueError, ColdBath, z, h, 2.0 * capacity / leak)

    def test_contact_insulation_applies_only_to_exposed_upward_faces(self):
        from scripts.research.thermal_bound import ColdBath
        from drillbench.studio.thermometry import PROPERTIES, Tissue as T

        z = np.full((1, 1, 2), T.LIGAMENT)
        z[0, 0, 1] = T.FAT
        h = 0.25
        dt = 0.001
        p = PROPERTIES[T.FAT]
        bare = ColdBath(z, h, dt)
        covered = ColdBath(z, h, dt, cover=np.ones_like(z, float))
        a = bare.run(np.zeros_like(z, float), 1)
        b = covered.run(np.zeros_like(z, float), 1)
        self.assertEqual(a.temperature[0, 0, 0], b.temperature[0, 0, 0])
        self.assertAlmostEqual(
            a.cooling_j - b.cooling_j, 2 * h * 0.001 * p.conductivity * dt * 12.0
        )
        self.assertGreater(b.temperature[0, 0, 1], a.temperature[0, 0, 1])

    def test_cut_box_is_colder_than_the_full_box_even_with_cap_and_layer_transition(
        self,
    ):
        from scripts.research.thermal_bound import ColdBath
        from drillbench.studio.thermometry import Tissue as T

        z = np.full((7, 7, 7), T.FAT)
        z[3:, :, :] = T.NERVE
        z[:, :, -1] = 0
        source = np.zeros_like(z, float)
        source[1:6, 3, 3] = 0.125
        source[2, 3, 3] = 0.95
        core = np.s_[2:5, 2:5, 2:5]
        large = ColdBath(z, 0.2, 0.0005).run(source, 500)
        small = ColdBath(z[core], 0.2, 0.0005).run(source[core], 500)
        self.assertTrue(np.all(small.temperature <= large.temperature[core] + 1e-10))
        self.assertLess(small.temperature[2, 2, 2], large.temperature[core][2, 2, 2])
        self.assertGreater(small.vapor_j, 0.0)
        self.assertLess(small.error, 1e-11)
        self.assertLess(large.error, 1e-11)
        self.assertLessEqual(small.nerve_dose, large.nerve_dose)
        self.assertTrue(math.isfinite(large.nerve_dose))

    def test_reject_negative_sources_and_heat_applied_to_the_bath(self):
        from scripts.research.thermal_bound import ColdBath
        from drillbench.studio.thermometry import Tissue as T

        z = np.full((2, 2, 2), T.DURA)
        z[0, 0, 0] = 0
        b = ColdBath(z, 0.25, 0.001)
        self.assertRaises(ValueError, b.run, np.ones_like(z, float), 2)
        self.assertRaises(ValueError, b.run, -np.ones_like(z, float), 2)
        self.assertRaises(ValueError, b.run, np.full_like(z, np.nan, dtype=float), 2)

    def test_disjoint_source_removal_never_renormalises_power(self):
        from scripts.research.thermal_bound import ColdBath, split
        from drillbench.studio.thermometry import Tissue as T

        z = np.array([[[T.NERVE, T.FAT, T.VESSEL, T.LIGAMENT]]])
        q = np.array([[[0.01, 0.03, 0.12, 0.3]]])
        b = ColdBath(z, 0.25, 0.0005)
        results = split(b, q, 300, (0, 0, 1))
        self.assertEqual(set(results), {"all", "deep", "remainder"})
        self.assertAlmostEqual(results["deep"]["neighbourhood_j"], 0.04 * 0.15)
        self.assertAlmostEqual(results["remainder"]["neighbourhood_j"], 0.42 * 0.15)
        self.assertAlmostEqual(results["all"]["neighbourhood_j"], 0.46 * 0.15)
        for key in ("sensor_floor_rise_c", "nerve_floor_dose", "solid_vapor_j"):
            self.assertLessEqual(results["deep"][key], results["all"][key] + 1e-10)
            self.assertLessEqual(results["remainder"][key], results["all"][key] + 1e-10)

    def test_extreme_cooling_matches_cell_temperatures_of_the_independent_kernel(self):
        from scripts.research.thermal_bound import ColdBath
        from drillbench.studio.bioheat import Field
        from drillbench.studio.thermometry import Tissue as T

        labels = np.full((4, 5, 6), T.VESSEL, dtype=np.int32)
        labels[2:] = T.NERVE
        labels[0, :2, 1:3] = T.FAT
        labels[:2, 3:, 1:4] = T.LIGAMENT
        labels[:2, :, -1] = T.VOID
        rates = np.zeros_like(labels, dtype=float)
        rates[:, 2, 2] = (0.1, 0.4, 0.9, 0.3)
        m = ColdBath(labels, 0.25, 0.0005)
        expected = m.run(rates, 160)
        solver = Field(labels, 0.25, device="cpu")
        wall = np.zeros_like(rates)
        wall[labels != 0] = m.leak
        solver.boundary(wall)
        solver.source(rates)
        for _ in range(160):
            solver.advance(0.0005, float(rates.sum()), bath_c=25.0)
        active = labels != 0
        np.testing.assert_allclose(
            solver.temperature.numpy()[active],
            expected.temperature[active],
            rtol=0,
            atol=1e-10,
        )
        self.assertAlmostEqual(solver.vapor.numpy().sum(), expected.vapor_j, places=11)
        self.assertAlmostEqual(
            solver.dose.numpy()[labels == T.NERVE].max(), expected.nerve_dose, places=10
        )

    def test_match_by_source_share_position_and_thermal_support(self):
        from scripts.research.thermal_bound import compare

        area = dict(disc_mm2=1.8, wet_mm2=1.5, nerve_fraction=0.07)
        key = dict(n=3, covered=False, share=0.35, gap_mm=4 / 3)
        ref = dict(
            **key,
            depth_mm=0.6,
            position_mm=[0.2, -1.3, -7.8],
            area=area,
            grid_gap_mm=4 / 3,
            parts={
                "all": {
                    "solid_vapor_j": 3.0,
                    "sensor_floor_rise_c": 42.0,
                    "nerve_floor_dose": 17.0,
                }
            },
        )
        actual = dict(
            case=dict(**key, protocol="long", cut=True, watts=20),
            readout=dict(rise_1s_c=50.0),
            summary=dict(
                comparison_position_mm=ref["position_mm"],
                contact=dict(first=area),
                decision=dict(
                    grid_gap_mm=4 / 3, nerve_dose=19.0, energy=dict(solid_vapor_j=4.0)
                ),
            ),
        )
        self.assertAlmostEqual(compare([ref], actual)["temperature_margin_c"], 8.0)
        self.assertRaises(ValueError, compare, [dict(ref, covered=True)], actual)
        self.assertRaises(ValueError, compare, [dict(ref, share=0.2)], actual)
        self.assertRaises(
            ValueError, compare, [dict(ref, position_mm=[0.0, 0.0, 0.0])], actual
        )
        self.assertRaises(ValueError, compare, [ref, ref], actual)
        actual["readout"]["rise_1s_c"] = 28.0
        self.assertRaises(ValueError, compare, [ref], actual)

    def test_archive_has_paired_clocks_and_separate_sinks_for_every_source_subset(self):
        import json
        from pathlib import Path
        from itertools import product

        path = Path(__file__).resolve().parents[1] / "benchmarks" / "thermal-bound.json"
        full = json.loads(path.read_text())
        self.assertEqual(full["schema"], "drillbench.thermal-bound/1")
        rows = full["rows"]
        expected = set(
            product(
                (3, 6),
                (2 / 3, 4 / 3, 2.0),
                (0.3, 0.6, 1.2),
                (0.2, 0.35, 0.5),
                (True, False),
            )
        )
        key = ("n", "gap_mm", "depth_mm", "share", "covered")
        self.assertEqual(len(rows), 108)
        self.assertEqual({tuple(r[k] for k in key) for r in rows}, expected)
        for r in rows:
            self.assertTrue(0 < r["minimum_weight"] < 1.0)
            parts = r["parts"]
            p = parts["all"]
            self.assertAlmostEqual(
                r["pulse_j"],
                r["saline_not_modelled_j"]
                + r["exterior_source_j"]
                + p["neighbourhood_j"],
            )
            self.assertAlmostEqual(
                p["neighbourhood_j"],
                parts["deep"]["neighbourhood_j"]
                + parts["remainder"]["neighbourhood_j"],
            )
            for a in parts.values():
                self.assertAlmostEqual(
                    a["neighbourhood_j"],
                    a["stored_j"] + a["removed_j"] + a["solid_vapor_j"],
                    places=10,
                )
                self.assertLessEqual(a["heat_error"], 1.0e-6)
                self.assertGreaterEqual(a["solid_vapor_j"], 0.0)
                for k in ("sensor_floor_rise_c", "nerve_floor_dose", "solid_vapor_j"):
                    self.assertLessEqual(a[k], p[k] + 1.0e-10)
