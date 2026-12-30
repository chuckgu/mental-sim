"""The actual deformed boundary supplies both the liquid cells and the camera."""

from unittest import TestCase
import numpy as np


class WindowTests(TestCase):
    def test_upper_envelope_is_piecewise_linear_and_accepts_overhangs(self):
        from drillbench.studio.flex_window import envelope

        x = np.linspace(-2, 2, 17)
        y = np.linspace(-2, 2, 11)
        flat = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
        p = np.column_stack((flat, flat[:, 0] + 0.4 * flat[:, 1]))
        vertices = np.concatenate(
            (p, p - [0, 0, 2], np.array([[0, 0, -3], [0, 1, 2], [0, 1, -1]]))
        )
        faces = np.array([[0, 1, 2], [1, 2, 3], [4, 6, 5], [5, 7, 6], [8, 9, 10]])
        h = envelope(vertices, faces, x, y)
        mask = (np.abs(x[:, None]) <= 1) & (np.abs(y[None, :]) <= 1)
        self.assertTrue(np.isneginf(h[~mask]).all())
        np.testing.assert_allclose(
            h[mask], (x[:, None] + 0.4 * y[None, :])[mask], atol=1e-12
        )

    def test_thickest_fixture_retains_the_space_below_the_ligament(self):
        from drillbench.studio.flex_window import Window, Deep
        from drillbench.studio.current import Chamber
        from drillbench.studio.lamina import TOP
        from drillbench.studio.embed import TAGS

        for name in ("dura", "ligament"):
            w = Window(19 / 3, name)
            for n in (3, 6):
                b = Deep(1 / n)
                self.assertLess(b.lower[2], -9.0)
                np.testing.assert_array_equal(b.lower[:2], Chamber(1 / n).lower[:2])
                vertices, faces, normals, tags = w.parts()[-1]
                self.assertTrue(np.all(tags == TAGS[name]))
                np.testing.assert_array_equal(w.body.skin.faces, faces)
                np.testing.assert_allclose(vertices - TOP, w.body.x, atol=1e-12)
                self.assertTrue(np.isfinite(normals).all())
                solid = w.cells(b)
                room = w.space(b)
                self.assertTrue(room.any())
                self.assertFalse((room & solid).any())
                self.assertEqual(solid.shape, b.shape)
                self.assertTrue(solid[b.shape[0] // 2, b.shape[1] // 2, 1])

    def test_displacing_a_real_skin_changes_identical_rays_in_both_grids(self):
        from drillbench.studio.flex_window import Window, Deep, envelope
        from drillbench.studio.contact_field import Tool
        from drillbench.studio.lamina import TOP, RADIUS

        for name in ("dura", "ligament"):
            w = Window(6.0, name)
            grid = Deep()
            a, b, z = grid.xyz
            before = w.cells(grid)
            state = w.body.solve([Tool.ball((0.2, 0.0, -w.floor_mm + RADIUS - 0.36))])
            w.body.accept(state)
            after = w.cells(grid)
            vertices, faces, _, _ = w.parts()[-1]
            screen = envelope(vertices - TOP, faces, a.ravel(), b.ravel())
            inner = (abs(a) < 2.9) & (abs(b) < 3.9)
            expected = (z < screen[:, :, None] + 1e-6) & inner
            np.testing.assert_array_equal(
                after & inner & (z > grid.lower[2]), expected & (z > grid.lower[2])
            )
            self.assertGreater(int(np.sum(before & ~after)), 0)
            self.assertTrue(w.space(grid)[before & ~after].all())

    def test_active_mouth_is_off_axis_and_conservative(self):
        from drillbench.studio.flex_window import Window

        w = Window(6.0, "ligament")
        clear = w.influence((0.0, 0.0, -5.0))
        self.assertEqual(clear.open_fraction, 1.0)
        self.assertFalse(clear.load(0.0, 0.0).any())
        lip = w.influence((1.55, 0.0, -w.floor_mm + 0.04))
        self.assertTrue(0 < lip.open_fraction < 1)
        q = lip.load(15.0, lip.open_fraction)
        self.assertAlmostEqual(q[:, 2].sum(), 0.015)
        self.assertTrue((q[:, 2] >= 0).all())
        self.assertGreater(q[:, 2] @ w.body.x[:, 0] / 0.015, 1.0)
        self.assertFalse(q[w.body.solid.fixed].any())
        self.assertAlmostEqual(
            lip.load(15.0, 0.0)[:, 2].sum(), 0.015 * (1.0 - lip.open_fraction)
        )
        self.assertFalse(lip.load(0.0, lip.open_fraction).any())
