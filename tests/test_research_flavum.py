"""Mechanics checks for the pressurised tube and a hidden tensile link."""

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
