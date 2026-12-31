"""A changed target and a displaced surface at a locked target differ."""

import unittest
import json
from pathlib import Path
import numpy as np
from scripts.research.laminar_location import directions, contours, motion
from drillbench.studio.laminar_window import Site, axis_frame


class LocationCheck(unittest.TestCase):
    def test_only_development_sites_used_and_floor_relief_bound_recomputed(self):
        from scripts.research.laminar_location import assess
        from drillbench.navigation import HELD_OUT

        with self.assertRaises(ValueError):
            assess(HELD_OUT[0])
        base = Path(__file__).resolve().parents[1] / "benchmarks"
        book = json.loads((base / "laminar-development.json").read_text())
        observed = json.loads((base / "laminar-location.json").read_text())
        original = [r for scan in book["scans"] for r in scan["windows"]]
        self.assertEqual(observed["directions"], len(directions()))
        kept = 0
        n = 0
        for a, b in zip(original, observed["windows"], strict=True):
            self.assertEqual((a["site"], a["status"]), (b["site"], b["status"]))
            if b["status"] != "measured":
                continue
            np.testing.assert_allclose(a["center_rsp_mm"], b["center_rsp_mm"])
            T = axis_frame(-1 if b["site"].endswith("-L") else 1)
            both = [b["outward"], b["inward"]]
            for result in both:
                delta = T.T @ result["delta_rsp_mm"]
                self.assertAlmostEqual(
                    np.linalg.norm(delta[:2]), result["line_shift_mm"]
                )
                self.assertGreater(result["at_moved_site"]["inner_span_mm"], 0.6)
            if "-L4-" in a["site"]:
                n += 1
                kept += (
                    min(
                        [v["min_inner_span_mm"] for v in both]
                        + [a["half_voxel"]["min_inner_span_mm"]]
                    )
                    > 0.6
                )
        self.assertEqual((n, kept), (14, 5))

    def test_half_native_voxel_moves_a_plane_by_the_expected_distance(self):
        # 2 mm along patient R and 0.5 mm per sample in a posterior scout.
        i = np.arange(-8, 9.0)
        a = np.broadcast_to(i[:, None, None], (len(i), 9, 9)).astype("f") * 0.5
        up, down = contours(a, np.diag([2.0, 1.0, 1.0]))
        self.assertAlmostEqual(up[8, 4, 4], 1.0)
        self.assertAlmostEqual(down[8, 4, 4], -1.0)
        self.assertEqual(len(directions()), 386)
        self.assertEqual(len(set(map(tuple, directions()))), 386)

    def test_rotated_oblique_wall_uses_full_millimetre_transform(self):
        i, j, k = np.mgrid[-6:7, -6:7, -6:7]
        n = np.array([0.1, -0.4, 0.6])
        f = (n[0] * i + n[1] * j + n[2] * k) * 0.5
        a = axis_frame(-1) @ np.diag([3.0, 1.0, 1.0])
        up, down = contours(f, a)
        reach = 0.5 * np.linalg.norm(n @ a)
        self.assertAlmostEqual(up[6, 6, 6], reach, delta=0.02)
        self.assertAlmostEqual(down[6, 6, 6], -reach, delta=0.02)

    def test_change_of_depth_alone_does_not_move_the_tool_line(self):
        axis = axis_frame(1)
        base = Site(1, np.zeros(3), -10, 5, 4)
        actual = Site(1, axis @ np.array([0.0, 0.0, 1.4]), -11, 5, 4.0)
        self.assertAlmostEqual(motion(base, actual)["line_shift_mm"], 0.0)
        actual = Site(1, axis @ np.array([0.3, -0.4, 1.4]), -11, 5, 4.0)
        self.assertAlmostEqual(motion(base, actual)["line_shift_mm"], 0.5)
