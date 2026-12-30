"""A displaced membrane can change liquid volumes without switching a single cell."""

from unittest import TestCase
import numpy as np

from drillbench.studio.patch_pressure import Patch, ProjectionError
from drillbench.studio.flex_window import Deep, Window
from drillbench.studio.wet_cells import evaluate, faces_in


def geometry(slope=(0.0, 0.0), h=0.0, side=1.0):
    p = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    sheet = np.column_stack([p, h + p @ slope])
    return Patch([[0, 1, 2], [0, 2, 3]], side_mm=side), sheet


class CutCells(TestCase):
    def test_diagonal_cuts_one_cube_exactly_in_half(self):
        area, points = geometry((1.0, 0.0))
        cell = evaluate(area, points, ([-0.5, 0.5],) * 3)
        self.assertAlmostEqual(cell.volume_mm3.item(), 0.5)
        for face, expected in zip(
            cell.area_mm2, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], strict=True
        ):
            np.testing.assert_allclose(face.ravel(), expected, atol=1.0e-13)
        np.testing.assert_allclose(cell.closure_mm2(), [-1.0, 0.0, 1.0], atol=1.0e-13)

    def test_planar_change_far_below_one_cell_moves_the_right_volume(self):
        patch, points = geometry()
        ax = (
            np.array([-0.5, -0.17, 0.18, 0.5]),
            np.array([-0.5, -0.2, 0.5]),
            np.array([-0.5, 0.0, 0.5]),
        )
        a = evaluate(patch, points, ax)
        d = 1.0e-5
        b = evaluate(patch, points + [0.0, 0.0, -d], ax)
        self.assertAlmostEqual(b.volume_mm3.sum() - a.volume_mm3.sum(), d, 13)
        self.assertAlmostEqual(a.area_mm2[2][:, :, 1].sum(), 0.0)
        self.assertAlmostEqual(b.area_mm2[2][:, :, 1].sum(), 1.0)
        self.assertAlmostEqual(a.volume_mm3[:, :, 0].sum(), 0.0)
        self.assertAlmostEqual(b.volume_mm3[:, :, 0].sum(), d, 13)

    def test_mesh_both_diagonals_and_explicitly_shared_cell_faces(self):
        patch, p = geometry((0.2, -0.3), h=-0.15)
        alt = Patch([[0, 1, 3], [1, 2, 3]], side_mm=1.0)
        axes = (
            np.linspace(-0.5, 0.5, 10),
            np.linspace(-0.5, 0.5, 7),
            np.linspace(-0.55, 0.5, 8),
        )
        a = evaluate(patch, p, axes)
        b = evaluate(alt, p, axes)
        self.assertAlmostEqual(a.volume_mm3.sum(), 0.65)
        np.testing.assert_allclose(a.volume_mm3, b.volume_mm3, atol=1.0e-13)
        for k in range(3):
            self.assertEqual(a.area_mm2[k].shape[k], len(axes[k]))
            np.testing.assert_allclose(a.area_mm2[k], b.area_mm2[k], atol=1.0e-13)
        np.testing.assert_allclose(
            a.closure_mm2(), patch.integrate(p).gradient.sum(0), atol=1.0e-12
        )

    def test_clipping_stops_at_physical_bottom_and_top(self):
        patch, p = geometry()
        for shift, amount in [(1.5, 0.0), (-1.5, 1.0)]:
            a = evaluate(patch, p + [0.0, 0.0, shift], ([-0.5, 0.5],) * 3)
            self.assertAlmostEqual(a.volume_mm3.item(), amount, 13)
            for f in a.area_mm2:
                np.testing.assert_allclose(f, amount, atol=1.0e-13)
        # z=x, but only the central half in z is represented.
        patch, p = geometry((1.0, 0.0))
        a = evaluate(patch, p, ([-0.5, 0.5], [-0.5, 0.5], [-0.25, 0.25]))
        self.assertAlmostEqual(a.volume_mm3.item(), 0.25)
        np.testing.assert_allclose(a.closure_mm2(), [-0.5, 0.0, 0.5], atol=1.0e-13)

    def test_real_partial_faces_at_centre_and_off_centre(self):
        for tissue in ("dura", "ligament"):
            w = Window(6.0, tissue)
            p = w.body.rest.copy()
            for centre in [(0.0, 0.0), (0.4, 0.5)]:
                patch = Patch(w.body.skin.faces, centre)
                mat = patch.integrate(p)
                for n in (3, 6):
                    box = Deep(1.0 / n)
                    axes = faces_in(box, patch)
                    self.assertEqual(len(axes[2]), box.shape[2] - 1)
                    self.assertAlmostEqual(axes[2][0], box.lower[2])
                    self.assertAlmostEqual(axes[2][-1], -box.lower[2])
                    a = evaluate(patch, p, axes)
                    self.assertAlmostEqual(
                        a.volume_mm3.sum(),
                        -9.0 * box.lower[2] - mat.height_mm3,
                        places=10,
                    )
                    np.testing.assert_allclose(
                        a.closure_mm2(), mat.gradient.sum(0), atol=1.0e-10
                    )

    def test_invalid_geometry_rejected_before_kernel_access(self):
        patch, p = geometry()
        bad = ([-1.0, 1.0],) * 3
        with self.assertRaises(ValueError):
            evaluate(patch, p, bad)
        with self.assertRaises(ValueError):
            evaluate(patch, p, ([-0.5, 0.5], [-0.5, 0.5], [0.0, 0.0]))
        with self.assertRaises(ValueError):
            evaluate(patch, p, ([-0.5, 0.5], [-0.5, 0.5], [0.0, np.inf]))
        with self.assertRaises(ProjectionError):
            evaluate(patch, p[::-1], ([-0.5, 0.5],) * 3)

    def test_every_oblique_cut_against_independent_half_space_hulls(self):
        # Intersect all 12 cube edges with one plane and take convex hulls.
        # The native path clips the two surface triangles and integrates heights.
        from itertools import product
        from scipy.spatial import ConvexHull

        rng = np.random.default_rng(88512)
        vertices = np.array(list(product((-0.5, 0.5), repeat=3)))
        arcs = [
            (i, j)
            for i in range(8)
            for j in range(i)
            if np.count_nonzero(vertices[i] != vertices[j]) == 1
        ]
        for a, b, h in rng.uniform((-1.6, -1.6, -0.42), (1.6, 1.6, 0.42), (64, 3)):
            patch, p = geometry([a, b], h)
            cell = evaluate(patch, p, ([-0.5, 0.5],) * 3)
            height = vertices @ np.array([-a, -b, 1.0]) - h
            pts = list(vertices[height > 0])
            for i, j in arcs:
                if height[i] * height[j] < 0:
                    t = height[i] / (height[i] - height[j])
                    pts.append(vertices[i] + t * (vertices[j] - vertices[i]))
            pts = np.array(pts)
            self.assertAlmostEqual(
                ConvexHull(pts).volume, cell.volume_mm3.item(), places=12
            )
            for axis, faces in enumerate(cell.area_mm2):
                for q, wall in zip(faces.ravel(), [-0.5, 0.5], strict=True):
                    face = np.delete(pts[pts[:, axis] == wall], axis, axis=1)
                    self.assertAlmostEqual(
                        ConvexHull(face).volume if len(face) else 0.0, q, places=12
                    )
