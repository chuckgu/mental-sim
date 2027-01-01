"""Two fitted planes and a physically sampled coupon. CPU only."""

import math
import unittest

import numpy as np

from drillbench.studio.cut import Layer
from drillbench.studio.lamina import Experiment, Lamina, TOP, specimen
from drillbench.studio.laminar_window import Envelope
from drillbench.studio.wedge import Wedge, fit_planes


class Geometry(unittest.TestCase):
    def test_two_oblique_planes_in_a_swept_footprint(self):
        x, y = np.mgrid[-25:26, -32:33] * 0.2
        h = Envelope(4 + 0.21 * x - 0.13 * y, -5.9 - 0.35 * x + 0.23 * y, 0.2)
        fit = fit_planes(h)
        s = fit.wedge
        self.assertIsInstance(s, Lamina)
        self.assertAlmostEqual(s.thickness, 9.9)
        np.testing.assert_allclose(
            s.slopes, [[0.21, -0.13], [-0.35, 0.23]], atol=1.0e-12
        )
        self.assertAlmostEqual(s.inner_x_deg, math.degrees(math.atan(-0.35)))
        self.assertAlmostEqual(s.outer_y_deg, math.degrees(math.atan(-0.13)))
        np.testing.assert_allclose(s.heights(1.0, 1.0), [0.08, -10.02], atol=1.0e-12)
        np.testing.assert_allclose(fit.rms_mm, [0.0, 0.0], atol=1.0e-11)
        np.testing.assert_allclose(fit.peak_mm, [0.0, 0.0], atol=1.0e-11)
        self.assertAlmostEqual(fit.outer_center_mm, 4.0)

    def test_omit_the_two_unvisited_corners_but_not_the_last_cut(self):
        x, y = np.mgrid[-25:26, -32:33] * 0.2
        top = np.full(x.shape, 4.0)
        top[(x > 1.3) & (y > 2.8)] = 50.0
        s = fit_planes(Envelope(top, -3.0 + 0 * y, 0.2))
        self.assertAlmostEqual(s.wedge.thickness, 7.0, places=6)
        top[25, 44] = 5.0
        other = fit_planes(Envelope(top, -3.0 + 0 * y, 0.2))
        self.assertGreater(other.peak_mm[0], 0.9)

    def test_invalid_angle_layer_and_crossing_are_rejected(self):
        for change in (
            dict(outer_x_deg=90.0),
            dict(inner_y_deg=float("nan")),
            dict(shell=-0.25),
            dict(net=-1),
            dict(thickness=4.0, outer_y_deg=-45.0, inner_y_deg=45.0),
        ):
            with self.assertRaises(ValueError):
                Wedge(**change)

    def test_aperture_width_controls_the_first_edge_height(self):
        w = Wedge(inner_x_deg=18.0)
        right = w.heights(1.65, 0)[1]
        left = w.heights(-1.65, 0)[1]
        self.assertAlmostEqual(right - left, 3.3 * math.tan(math.radians(18)))

    def test_registration_never_changes_the_old_planar_case(self):
        with self.assertRaises(ValueError):
            Lamina(thickness=9.3)
        old = specimen(Experiment())
        new = specimen(Experiment(lamina=Wedge()))
        for name in ("field", "wear", "layers", "solid", "xyz", "base", "roof"):
            np.testing.assert_array_equal(getattr(new, name), getattr(old, name))
        self.assertIsNone(new.mineral)
        self.assertEqual(Experiment().version, 1)


class Stock(unittest.TestCase):
    def test_stock_dispatch_is_owned_by_the_specimen(self):
        class Custom(Lamina):
            def stock(self, case, h):
                return case.lamina, h

        item = Custom()
        self.assertEqual(specimen(Experiment(lamina=item), 0.25), (item, 0.25))
        with self.assertRaisesRegex(ValueError, "Different specimen"):
            Wedge().stock(Experiment(), 1 / 3)

    def test_angled_top_and_bottom_preserve_each_column_and_total_volume(self):
        for pitch in (1 / 3, 1 / 6):
            w = Wedge(
                thickness=9.16,
                outer_x_deg=15.0,
                outer_y_deg=-7.0,
                inner_x_deg=-5.0,
                inner_y_deg=18.0,
            )
            g = specimen(Experiment(lamina=w), pitch)
            x, y = np.meshgrid(g.axes[0] - TOP[0], g.axes[1] - TOP[1], indexing="ij")
            use = (abs(x) < 4.01) & (abs(y) < 5.01)
            top, base = w.heights(x, y)
            thickness = g.h * np.sum(g.solid * (1.0 - g.wear), axis=-1)
            np.testing.assert_allclose(thickness[use], (top - base)[use], atol=1.0e-10)
            self.assertAlmostEqual(
                thickness.sum() * pitch**2, use.sum() * pitch**2 * w.thickness
            )
            self.assertTrue(np.all(thickness[~use] == 0.0))
            lowest = np.min(
                np.where(g.solid, g.xyz[..., 2] - 0.5 * pitch, np.inf), axis=2
            )
            highest = np.max(
                np.where(g.solid, g.xyz[..., 2] + (0.5 - g.wear) * pitch, -np.inf),
                axis=2,
            )
            np.testing.assert_allclose(lowest[use] - TOP[2], base[use], atol=1.0e-10)
            np.testing.assert_allclose(highest[use] - TOP[2], top[use], atol=1.0e-10)
            np.testing.assert_allclose(g.field.sum(2) * pitch, thickness, atol=3.0e-6)

    def test_shell_is_measured_normal_to_each_face(self):
        w = Wedge(thickness=9.6, inner_x_deg=-24.0, outer_y_deg=30.0)
        g = specimen(Experiment(lamina=w), 0.2)
        x, y, z = (g.xyz[g.solid] - TOP).T
        z -= g.h * g.wear[g.solid] * 0.5
        a, b = w.heights(x, y)
        d = np.minimum(
            (a - z) * math.cos(math.radians(30.0)),
            (z - b) * math.cos(math.radians(24.0)),
        )
        self.assertTrue(np.all(g.layers[g.solid][d < 1.2199] == Layer.CORTEX))
        self.assertTrue(np.all(g.layers[g.solid][d > 1.2201] != Layer.CORTEX))
        self.assertTrue(np.all(g.layers[g.solid][d > 1.56] == Layer.TRABECULAR))

    def test_an_initial_partial_cell_is_never_counted_as_an_excision(self):
        w = Wedge(thickness=9.2, inner_x_deg=15.0)
        g = specimen(Experiment(lamina=w))
        where = np.nonzero(g.solid & (g.wear > 0.25) & (g.wear < 0.75))
        self.assertGreater(len(where[0]), 0)
        self.assertEqual(g.total_mm3, 0)
        before = g.remaining_mm.copy()
        take = 1.0 - g.wear[where]
        g._apply(where, take)
        self.assertAlmostEqual((before - g.remaining_mm).sum(), take.sum() * g.h)
        self.assertAlmostEqual(g.layer_mm3.sum(), take.sum() * g.h**3)
        np.testing.assert_allclose(
            g.remaining_mm, (g.solid * (1 - g.wear)).sum(-1) * g.h, atol=1.0e-10
        )

    def test_foam_follows_cortex_and_leaves_marrow(self):
        from drillbench.studio.fluted import SPACED

        w = Wedge(thickness=6.0, outer_y_deg=-13.0, inner_x_deg=18.0, net=0)
        g = specimen(Experiment(lamina=w, fluted_law=SPACED))
        i = g.solid & (g.layers == Layer.TRABECULAR)
        self.assertGreater(np.ptp(g.mineral[i]), 0.75)
        self.assertAlmostEqual(g.mineral[i].mean(), 0.24, delta=0.06)
        self.assertAlmostEqual(
            g.mineral[g.solid & (g.layers == Layer.CORTEX)].mean(),
            g.mill.composition.cortex,
            delta=0.035,
        )

    def test_zero_angle_moves_the_same_arm_in_the_same_material(self):
        from drillbench.studio.sweep import Sweep, Action

        a, b = (Sweep(Experiment(lamina=w)) for w in (Lamina(), Wedge()))
        for velocity in ((0.0, 0.0, -0.7), (0.0, 1.0, 0.0)):
            for _ in range(110):
                x, y = (run.step(Action(velocity, 80000.0)).sample for run in (a, b))
                np.testing.assert_array_equal(x.force_n, y.force_n)
                np.testing.assert_array_equal(x.tip_mm, y.tip_mm)
                self.assertEqual(x.cut.removed_mm3, y.cut.removed_mm3)
        self.assertGreater(a.grid.total_mm3, 0.1)
        self.assertEqual(a.grid.total_mm3, b.grid.total_mm3)

    def test_opening_wall_not_rounded_to_nearest_grid_cell(self):
        from drillbench.studio.sweep import Sweep, Action

        w = Wedge(thickness=5.07, outer_y_deg=-15.0, inner_x_deg=10.0)
        e = Experiment(lamina=w)
        run = Sweep(e, start=w.start_mm(e))
        for _ in range(560):
            run.step(Action((0.0, 0.0, -2.5), 80000.0))
        g = run.grid
        self.assertGreater(g.total_mm3, 0.1)
        self.assertAlmostEqual(
            (g.initial_mm - g.remaining_mm).sum() * g.h**2, g.total_mm3, places=7
        )
        self.assertAlmostEqual(g.residual_j, 0, places=9)


class PublicSlopes(unittest.TestCase):
    def test_development_plane_residuals(self):
        import json
        from pathlib import Path

        path = (
            Path(__file__).resolve().parents[1] / "benchmarks/laminar-development.json"
        )
        sites = [
            s
            for c in json.loads(path.read_text())["scans"]
            for s in c["windows"]
            if s["status"] == "measured"
        ]
        levels = {
            "L3": (18.09, 6.23, 0.166, 0.487),
            "L4": (18.24, 11.60, 0.127, 0.400),
            "L5": (7.19, 18.09, 0.156, 0.503),
        }
        for level, expected in levels.items():
            fits = [
                fit_planes(Envelope.unpack(s["patch"]))
                for s in sites
                if level in s["site"]
            ]
            values = np.median(
                [
                    [
                        abs(f.wedge.inner_x_deg),
                        abs(f.wedge.inner_y_deg),
                        f.rms_mm[1],
                        f.peak_mm[1],
                    ]
                    for f in fits
                ],
                axis=0,
            )
            np.testing.assert_allclose(values[:2], expected[:2], atol=0.005)
            np.testing.assert_allclose(values[2:], expected[2:], atol=0.0005)
