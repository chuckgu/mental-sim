"""Tilt the specimen for the optical control without changing the chosen entry."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.research import wedge_dock as dock
from scripts.research.wedge_study import Job, Wedge
from scripts.research.wedge_cut import Track, Timeout


class Reorientation(unittest.TestCase):
    def test_exact_dual_planes_and_the_changed_exit(self):
        for ax, ay, bx, by in [(0, 0, 0, 0), (18, -26, -15, -20), (-24, 12, -19, 11)]:
            w = Wedge(
                thickness=9.5,
                outer_x_deg=ax,
                outer_y_deg=ay,
                inner_x_deg=bx,
                inner_y_deg=by,
                net=8,
            )
            sample, basis = dock.rotate(w)
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1.0e-14)
            self.assertAlmostEqual(np.linalg.det(basis), 1.0)
            self.assertAlmostEqual(basis[0, 1], 0.0)
            self.assertGreater(basis[1, 1], 0.0)
            np.testing.assert_allclose(basis[:, 2], w.normals[0])
            self.assertEqual(
                (sample.outer_x_deg, sample.outer_y_deg, sample.net), (0.0, 0.0, w.net)
            )
            for x, y in [(0, 0), (-0.9, -1.3), (1, 1.5)]:
                for i, z in enumerate(sample.heights(x, y)):
                    a, b, c = basis @ [x, y, z]
                    self.assertAlmostEqual(c, w.heights(a, b)[i], places=11)
            geo = dock.geometry(w)
            shift = -sample.thickness * basis[:2, 2]
            np.testing.assert_allclose(geo["exit_xy_mm"], shift)
            self.assertAlmostEqual(geo["shift_mm"], np.linalg.norm(shift))
        self.assertEqual(dock.rotate(Wedge())[0], Wedge())

    def test_parallel_oblique_planes_remove_both_slopes_and_shorten_the_cut(self):
        w = Wedge(thickness=10, outer_x_deg=30, inner_x_deg=30)
        new, _ = dock.rotate(w)
        self.assertAlmostEqual(new.thickness, 10 * np.cos(np.pi / 6))
        self.assertAlmostEqual(new.inner_x_deg, 0)
        self.assertAlmostEqual(new.inner_y_deg, 0)
        self.assertFalse(dock.geometry(w)["exit_in_window"])

    def test_entry_that_hits_the_old_inner_centre_lies_on_outer_face(self):
        w = Wedge(thickness=9.0, outer_x_deg=22.0, outer_y_deg=-17.0, inner_y_deg=14.0)
        pose = dock.geometry(w)
        p = np.array([0, 0, -w.thickness]) + pose["retarget_depth_mm"] * w.normals[0]
        np.testing.assert_allclose(p[:2], pose["retarget_entry_xy_mm"])
        self.assertAlmostEqual(w.heights(*p[:2])[0], p[2])
        self.assertFalse(pose["retarget_in_window"])

    def test_an_opening_far_from_the_original_centre_cannot_recover_the_target(self):
        # One column in a large field, measured on the new axis.
        frame = SimpleNamespace(
            axes=(np.array([0.0]), np.array([0.0])), opened=np.ones((1, 1), bool), h=0.5
        )
        for angle, expected in [(0, 0.25), (30, 0)]:
            w = Wedge(thickness=10, outer_x_deg=angle, inner_x_deg=angle)
            area = dock.original_area(frame, w)
            self.assertAlmostEqual(area, expected)
        tilted = Wedge(thickness=6, outer_x_deg=10, inner_x_deg=10)
        self.assertAlmostEqual(
            dock.original_area(frame, tilted), 0.25 * np.cos(np.pi / 18)
        )

    def test_no_duplicate_angular_or_registration_runs(self):
        j = Job("nominal", "008-L4-L", "along", Wedge())
        self.assertTrue(dock.eligible(j))
        for other in (
            replace(j, group="offset"),
            replace(j, kind="plate"),
            replace(j, mode="normal"),
            replace(j, group="curved"),
        ):
            self.assertFalse(dock.eligible(other))


class Receipt(unittest.TestCase):
    def test_view_cannot_be_substituted_from_a_later_pass(self):
        from scripts.research import wedge_study as st
        from scripts.research import wedge_sight as sight

        site = Job("nominal", "005-L4-R", "along", Wedge(thickness=8, net=3))
        w = site.sample
        margins = list(dock.path(Track(w, "along")))
        frame = sight.Frame(
            (np.arange(1.0), np.arange(1.0), np.arange(-9.0, 2.0)),
            1.0,
            np.zeros((1, 1, 11), bool),
            np.ones((1, 1), bool),
            np.ones((1, 1), bool),
            margins[1][0],
            2.0,
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cap = sight.Capture()
            cap.frame = frame
            grid = cap.save(dock.snapshot(root, site))
            data = np.array([[0, 0, -4.0, 1, 0, 0], [0, 0, -7.0, 2, 1, 1]])
            times = [dict(end_s=i + 1.0, margin_mm=margins[i][0]) for i in range(2)]

            def save():
                row = dict(
                    trace=st.fingerprint(data),
                    readings=times,
                    first_s=2.0,
                    reason="opened",
                )
                info = dict(input=dock.config(site), grid=grid, results=dict(dock=row))
                st._write(root / "dock", site, info, dict(dock=data))

            save()
            self.assertEqual(dock.read(root, site)["original_mm2"], 1.0)
            self.assertFalse(dock.simulate(root, site))
            data[0, 4] = 1.0
            save()
            with self.assertRaisesRegex(ValueError, "traversal"):
                dock.read(root, site)
            data[0, 4] = 0.0
            save()
            np.savez(st.paths(root / "dock", site)[1], dock=data + 1)
            with self.assertRaisesRegex(ValueError, "trace"):
                dock.read(root, site)


class FirstOpening(unittest.TestCase):
    def test_stops_only_after_full_traversal_no_inner_height_input(self):
        class Plant:
            def __init__(self):
                self.world = SimpleNamespace(grid=SimpleNamespace(elapsed=0.0))
                self.path = []

            def go(self, motion):
                self.path.append(motion.goal)
                self.world.grid.elapsed += 0.1

        class Survey:
            def __init__(self):
                self.levels = []

            def record(self, g, margin, t):
                self.levels.append(margin)
                self.frame = SimpleNamespace(opened=np.array([margin < 0.2]))

        a, s = Plant(), Survey()
        track = Track(Wedge(thickness=8), "along")
        reason = dock.first(a, track, s)
        self.assertEqual(reason, "opened")
        self.assertAlmostEqual(s.levels[-1], 0.15)
        self.assertAlmostEqual(s.levels[-2], 0.45)
        self.assertAlmostEqual(len(a.path) % 2, 0)
        self.assertEqual(a.path[-1][1], -a.path[-2][1])
        with patch.object(a, "go", side_effect=Timeout("shaft")):
            self.assertEqual(dock.first(a, track, s), "stalled")
