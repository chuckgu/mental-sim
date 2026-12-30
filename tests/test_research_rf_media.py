"""Material units for the submerged current experiment."""

from unittest import TestCase
import math
import numpy as np


class Dispersion(TestCase):
    def test_debye_peak_and_dc(self):
        from scripts.research.dispersion import conductivity, EPSILON

        t = 1e-8
        w = 1 / t
        x = [3, 0, 1, 0, 100, 10, 0, 0.1, 0, 1, 0, 0, 20, 0]
        self.assertAlmostEqual(
            conductivity(x, w / (2 * math.pi)), 0.1 + 50 * w * EPSILON
        )
        self.assertAlmostEqual(conductivity(x, 1e-8), 0.1)
        for f in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                conductivity(x, f)
        for params in (x[:-1], x + [3], [math.nan] * 14, [-1] * 14):
            with self.assertRaises(ValueError):
                conductivity(params, 460000)

    def test_registered_values_at_460_khz(self):
        from drillbench.studio.rf_media import tissue_table, Tissue as T

        sigma = tissue_table()
        self.assertEqual(sigma[T.VOID], 0)
        for tag, value in (
            (T.LIGAMENT, 0.391),
            (T.VESSEL, 0.324),
            (T.NERVE, 0.109),
            (T.FAT, 0.0437),
            (T.DURA, 0.503),
            (T.BLOOD, 0.742),
            (T.WATER, 2.0),
            (T.CORTICAL, 0.022),
            (T.CANCELLOUS, 0.086),
        ):
            self.assertLess(abs(sigma[tag] - value), 0.0005)
        for f in (0.025, 0.078):
            v = tissue_table(f)
            self.assertEqual(v[T.FAT], f)
            self.assertEqual(np.count_nonzero(sigma != v), 1)
        for f in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                tissue_table(f)

    def test_salinity_blood_and_dry_limit(self):
        from drillbench.studio.rf_media import conductivity_map, Tissue as T

        a = np.array(
            [T.VOID, T.VOID, T.VOID, T.VOID, T.VESSEL, T.FAT, T.WATER]
        ).reshape(7, 1, 1)
        water = np.array([1, 1, 1, 0, 0, 0, 0], bool).reshape(a.shape)
        c = np.array([0, 0.5, 1, 0, 0, 0, 0]).reshape(a.shape)
        sigma = conductivity_map(a, water, c)
        self.assertAlmostEqual(sigma[0, 0, 0], 1.45)
        self.assertAlmostEqual(sigma[1, 0, 0], 0.5 * (sigma[0, 0, 0] + sigma[2, 0, 0]))
        self.assertAlmostEqual(sigma[2, 0, 0], 0.74233, places=4)
        self.assertEqual(sigma[3, 0, 0], 0)
        np.testing.assert_allclose(
            conductivity_map(a, water, c, dry=np.ones_like(water)), 1e-4 * sigma
        )
        for bad in ((water, 1.1 * c), (water, -c), (~water, c), (water, c[2:])):
            with self.assertRaises(ValueError):
                conductivity_map(a, *bad)

    def test_inventory_units_and_no_negative_or_nonfinite_values(self):
        from drillbench.studio.rf_media import full_latent, Tissue as T

        labels = np.array([T.VOID, T.FAT, T.LIGAMENT, T.VESSEL], int)
        b = full_latent(labels, 1.0)
        self.assertEqual(b[0], 0)
        self.assertAlmostEqual(b[1], 0.15 * 0.911 * 2.2564)
        self.assertAlmostEqual(b[2], 0.65 * 1.142 * 2.2564)
        self.assertAlmostEqual(b[3], 0.65 * 1.102 * 2.2564)
        np.testing.assert_allclose(full_latent(labels, 0.5), b / 8)
        for bad in (np.array([-1, 1]), np.array([0, 100]), np.array([1.5])):
            with self.assertRaises(ValueError):
                full_latent(bad, 0.1)
        for h in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                full_latent(labels, h)


class VaporAudit(TestCase):
    def test_sensible_heat_precedes_exhaustion_and_extra_water_is_not_shared(self):
        from scripts.research.vapor_audit import budget

        z = budget(
            np.array([0.45, 0.15, 0]),
            np.array([0.25, 0.25, 0.25]),
            np.array([False, True, False]),
        )
        # The aggregate water inventory could account for all the energy,
        # but the first cell cannot borrow water from the third.
        self.assertAlmostEqual(z["booked_j"], 0.6)
        self.assertAlmostEqual(z["unfunded_j"], 0.2)
        self.assertAlmostEqual(z["ratio_max"], 1.8)
        self.assertAlmostEqual(z["water_required_mg"], 0.2 / 2.2564)
        self.assertEqual(z["over_cells"], 1)
        self.assertAlmostEqual(z["no_face_j"], 0.2)
        for a, b in (([np.nan], [1]), ([1], [0]), ([-1], [1]), ([1, 2], [2])):
            with self.assertRaises(ValueError):
                budget(np.array(a), np.array(b), np.ones(len(a), bool))

    def test_bound_recomputed_on_heterogeneous_contact(self):
        from scripts.research.vapor_audit import measure
        from scripts.research.thermal_bound import ColdBath
        from drillbench.studio.rf_media import Tissue as T

        labels = np.full((4, 4, 8), T.LIGAMENT)
        labels[:, :, 0:4] = T.FAT
        labels[0] = T.VOID
        power = np.zeros_like(labels, float)
        power[2, 2, 7] = 4
        h = 1 / 3
        bath = ColdBath(labels, h, 0.001)
        rows = measure(labels, h, bath, power)
        self.assertEqual([r["time_s"] for r in rows], [0.025, 0.1, 0.25, 1.0])
        self.assertGreater(rows[-1]["unfunded_j"], 1)
        for r in rows:
            expected = bath.run(power, round(1000 * r["time_s"]))
            self.assertAlmostEqual(expected.vapor_j, r["booked_j"], places=10)
        sham = measure(labels, h, bath, power * 0)
        self.assertTrue(all(r["over_cells"] == 0 and r["booked_j"] == 0 for r in sham))

    def test_published_witness_matches_both_legacy_diagnostics(self):
        from scripts.research.vapor_audit import compare
        from pathlib import Path
        import json

        root = Path(__file__).resolve().parents[1] / "benchmarks"
        data = json.loads((root / "vapor-audit.json").read_text())
        self.assertEqual(compare(data["rows"], root), data["legacy_error_j"])
        for r in data["rows"]:
            self.assertEqual([s["time_s"] for s in r["samples"]], [0.025, 0.1, 0.25, 1])
            last = 0
            for m in r["samples"]:
                self.assertTrue(
                    0
                    <= m["no_face_j"]
                    <= m["unfunded_j"]
                    <= m["booked_j"]
                    <= 7 * m["time_s"] + 1e-10
                )
                self.assertAlmostEqual(m["water_required_mg"] * 2.2564, m["unfunded_j"])
                self.assertGreaterEqual(m["unfunded_j"], last)
                last = m["unfunded_j"]
