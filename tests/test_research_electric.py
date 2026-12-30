"""Unit-voltage checks for the diagnostic bipolar source map."""

from unittest import TestCase
import numpy as np


class Conduction(TestCase):
    @staticmethod
    def slab(profile=(0.3, 0.3, 0.3, 0.3)):
        material = np.broadcast_to(
            np.array(profile, float), (5, 3, len(profile))
        ).copy()
        a = np.zeros_like(material)
        a[:, :, 0] = 1
        return material, a, a[:, :, ::-1].copy()

    def test_normal_current_and_heat_in_each_half_cell(self):
        from scripts.research.electric import solve

        for profile in ((0.3,) * 7, (0.05, 0.1, 0.7, 0.7, 0.05), (2.0, 0.5)):
            material, a, b = self.slab(profile)
            z = solve(material, 0.25, a, b)
            # One volt. Resistance of each full voxel in each parallel chain.
            r = 1 / (0.25e-3 * np.array(profile))
            amps = 1 / r.sum()
            v = 1 - amps * (np.cumsum(r) - 0.5 * r)
            self.assertAlmostEqual(z.current_a, 15 * amps, places=12)
            np.testing.assert_allclose(
                z.voltage_v, np.broadcast_to(v, material.shape), rtol=1e-10
            )
            np.testing.assert_allclose(
                z.heat_w, np.broadcast_to(amps**2 * r, material.shape), rtol=1e-10
            )
            self.assertAlmostEqual(z.heat_w.sum(), z.current_a, places=12)
            self.assertLess(z.current_error, 1e-10)
            self.assertLess(z.energy_error, 1e-10)
            self.assertLess(z.node_error, 1e-10)

    def test_partial_contacts_only_change_two_half_resistances(self):
        from scripts.research.electric import solve

        sigma, a, b = self.slab((1, 1, 1))
        z = solve(sigma, 0.5, a * 0.25, b * 0.5)
        # Two full steps between centres and two half-steps at each terminal.
        r = 2000 * np.array([2.5, 1, 1.5])
        self.assertAlmostEqual(z.current_a, 15 / r.sum(), places=12)
        np.testing.assert_allclose(z.heat_w[3, 2], r / r.sum() ** 2, rtol=1e-11)

    def test_heterogeneous_bridge_swapping_and_rescaling(self):
        from scripts.research.electric import solve

        rng = np.random.default_rng(218)
        sigma, a, b = self.slab()
        sigma = rng.uniform(0.15, 1.2, sigma.shape)
        a[1:] = 0
        b[0:4] = 0
        sigma[2, 1:, :] = 0
        z = solve(sigma, 0.1, a, b)
        self.assertTrue(np.all(z.heat_w[sigma == 0] == 0.0))
        self.assertGreater(np.sum(z.heat_w[2, 0]), 0)
        self.assertGreater(z.current_a, 0)
        self.assertTrue(np.all((z.voltage_v >= 0) & (z.voltage_v <= 1)))
        self.assertLess(z.node_error, 1e-8)
        other = solve(sigma * 4, 0.1, b, a)
        m = sigma > 0
        np.testing.assert_allclose(other.voltage_v[m] + z.voltage_v[m], 1.0, atol=1e-9)
        np.testing.assert_allclose(other.heat_w, z.heat_w * 4, atol=1e-14)
        self.assertAlmostEqual(other.current_a, 4 * z.current_a, places=11)

    def test_no_path_no_heat_and_floating_material_is_ignored(self):
        from scripts.research.electric import solve

        s, a, b = self.slab((1, 0, 1, 0, 1))
        with self.assertRaisesRegex(ValueError, "circuit"):
            solve(s, 0.2, a, b)
        s[0, 0] = 1
        s[1, :, 2] = 0
        z = solve(s, 0.25, a, b)
        self.assertGreater(z.current_a, 0)
        self.assertTrue(np.all(z.heat_w[2:, :, 2] == 0.0))
        self.assertTrue(np.isfinite(z.voltage_v).all())
        self.assertLess(z.current_error, 1e-9)

    def test_invalid_material_pitch_shape_and_terminals(self):
        from scripts.research.electric import solve

        s, a, b = self.slab()
        for args in [
            (s, 0, a, b),
            (s, np.inf, a, b),
            (-s, 0.1, a, b),
            (s, 0.5, a, -b),
            (s, 0.5, 1.1 * a, b),
            (s, 0.5, a, a),
            (s, 0.5, a[:1], b),
            (s.astype(complex), 0.5, a, b),
            (s * (1 - a), 0.5, a, b),
            (s, 0.5, a * np.nan, b),
            (s, np.nan, a, b),
            (s * np.nan, 0.5, a, b),
        ]:
            with self.assertRaises(ValueError):
                solve(*args)


class Poles(TestCase):
    def test_exact_area_when_subcell_contact_moves_or_rotates(self):
        from scripts.research.pole_study import terminals

        for pitch in (1 / 3, 1 / 6, 1 / 12):
            axis = pitch * np.arange(-18, 19)
            for centre in (0, 0.017, 0.12):
                for along in ("x", "y"):
                    for gap in (0.4, 0.8):
                        patch = np.zeros((37, 37, 2), bool)
                        patch[:, :, 0] = True
                        z = terminals(
                            axis - centre, axis + centre, patch, pitch, along, gap
                        )
                        for face in z:
                            self.assertAlmostEqual(face.sum() * pitch**2, 0.3)
                            self.assertEqual(face[:, :, 1].sum(), 0)
                            self.assertTrue(np.all((face >= 0) & (face <= 1)))
                        self.assertFalse(np.any((z[0] > 0) & (z[1] > 0)))

    def test_a_cleft_cannot_be_bridged_with_invented_contacts(self):
        from scripts.research.pole_study import terminals

        x = np.arange(-20, 21) * 0.1
        support = np.zeros((41, 41, 4), bool)
        support[:, :, 1] = True
        support[abs(x) < 0.35, :, 1] = False
        a, b = terminals(x, x, support, 0.1, "x", 0.4)
        self.assertAlmostEqual(a.sum() * 0.01, 0.15)
        self.assertAlmostEqual(b.sum() * 0.01, 0.15)
        self.assertFalse(np.any(a[abs(x) < 0.35]))
        with self.assertRaises(ValueError):
            terminals(x, x, support, 0.1, "tilted", 0.4)
        with self.assertRaises(ValueError):
            terminals(x, x, support, 0.1, "x", 0.02)
        with self.assertRaises(ValueError):
            terminals(x, x, support, 0.1, "x", 1.0)
        support[:, :, 2] = True
        with self.assertRaises(ValueError):
            terminals(x, x, support, 0.1, "x", 0.4)

    def test_geometry_axis_swap_exchanges_roles_of_electrodes(self):
        from scripts.research.pole_study import terminals

        x = np.arange(-10, 11) / 6
        support = np.ones((21, 21, 1), bool)
        for gap in (0.4, 0.8):
            p, n = terminals(x, x, support, 1 / 6, "x", gap)
            xp, xn = terminals(x, x, support, 1 / 6, "y", gap)
            np.testing.assert_allclose(p.swapaxes(0, 1), xp, atol=1e-12)
            np.testing.assert_allclose(n.swapaxes(0, 1), xn, atol=1e-12)

    def test_energy_is_kept_fixed_and_controls_are_paired(self):
        from scripts.research.pole_study import config, format_power
        from scripts.research.electric import solve

        sigma, a, b = Conduction.slab()
        s = solve(sigma, 1 / 3, a, b)
        self.assertAlmostEqual(format_power(s, 7).sum(), 7)
        self.assertFalse(format_power(s, 0).any())
        with self.assertRaises(ValueError):
            format_power(s, -1)
        self.assertEqual(len(set(config())), 20)
        self.assertEqual(sum(t[0] == 4 / 3 for t in config()), 12)
        self.assertEqual(sum(t[-1] == 1 for t in config()), 12)


class Archive(TestCase):
    def test_all_fields_close_and_each_comparison_uses_the_same_patch(self):
        import json
        from pathlib import Path
        from scripts.research.pole_study import config, WIDTH, LENGTH, WATTS

        root = Path(__file__).resolve().parents[1] / "benchmarks"
        saved = json.loads((root / "poles.json").read_text())
        reference = json.loads((root / "thermal-bound.json").read_text())["rows"]
        self.assertEqual(saved["schema"], "drillbench.pole-study/1")
        self.assertEqual((saved["width_mm"], saved["length_mm"]), (WIDTH, LENGTH))
        self.assertEqual(saved["duration_s"], 1)
        self.assertEqual(saved["tissue_j"], WATTS)
        self.assertEqual(saved["saline_not_modelled_j"], 20 - WATTS)
        self.assertCountEqual(
            [
                (r["n"], r["gap_mm"], r["axis"], r["spacing_mm"], r["fat_relative"])
                for r in saved["rows"]
            ],
            [(n, *c) for c in config() for n in (3, 6)],
        )
        for r in saved["rows"]:
            self.assertTrue(
                all(0 < area <= WIDTH * LENGTH + 1e-11 for area in r["areas_mm2"])
            )
            self.assertAlmostEqual(sum(r["tissue_j"].values()), 7, places=9)
            self.assertTrue(all(v >= 0 for v in r["tissue_j"].values()))
            self.assertEqual(r["tissue_j"]["void"] + r["tissue_j"]["water"], 0)
            for k in ("node_error", "current_error", "energy_error"):
                self.assertTrue(0 <= r[k] <= 1.0e-8)
            self.assertCountEqual([c["covered"] for c in r["cases"]], [True, False])
            for case in r["cases"]:
                arms = [
                    b
                    for b in reference
                    if b["n"] == r["n"]
                    and b["gap_mm"] == r["gap_mm"]
                    and b["depth_mm"] == 0.6
                    and b["share"] == 0.35
                    and b["covered"] == case["covered"]
                ]
                self.assertEqual(len(arms), 1)
                self.assertEqual(arms[0]["position_mm"], r["position_mm"])
                self.assertEqual(arms[0]["grid_gap_mm"], r["grid_gap_mm"])
                parts = case["parts"]
                whole = parts["all"]["neighbourhood_j"]
                self.assertAlmostEqual(whole + r["exterior_j"], 7, places=9)
                self.assertAlmostEqual(
                    parts["deep"]["neighbourhood_j"]
                    + parts["remainder"]["neighbourhood_j"],
                    whole,
                )
                self.assertLessEqual(
                    parts["deep"]["neighbourhood_j"],
                    r["tissue_j"]["nerve"] + r["tissue_j"]["fat"] + 1.0e-11,
                )
                for p in parts.values():
                    self.assertLessEqual(p["heat_error"], 1.0e-6)
                    self.assertAlmostEqual(
                        p["neighbourhood_j"],
                        sum(p[k] for k in ("stored_j", "removed_j", "solid_vapor_j")),
                    )
                    self.assertGreaterEqual(p["nerve_floor_dose"], 0)
                    self.assertLessEqual(
                        p["nerve_floor_dose"], parts["all"]["nerve_floor_dose"] + 1e-10
                    )
