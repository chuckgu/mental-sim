"""Sensor-only control and an independent full-sphere referee for the CT study."""

import json
import math
from pathlib import Path
import unittest
import numpy as np

from drillbench.studio.lamina import RADIUS
from drillbench.studio.wedge import Wedge
from scripts.research.breakthrough_signal import channels
from scripts.research.wedge_pose import Mount, Offset, Machine
from scripts.research.wedge_cut import (
    GAP,
    Archive,
    Track,
    Watch,
    Recorder,
    Motion,
    avoid,
    Trial,
)


class Policy(unittest.TestCase):
    def test_fixed_no_marker_rule_reaches_identical_samples(self):
        spec = json.loads(Path("benchmarks/breakthrough-rules.json").read_text())
        preset = spec["procedures"][0]
        self.assertFalse(preset["marker"])
        self.assertEqual(
            preset["settings"][preset["selected"]],
            {"signal": "pair10", "threshold": Watch.threshold},
        )
        stream = np.random.default_rng(11).normal(0, 0.02, size=(300, 7))
        stream[:, 1] = np.linspace(-1.5, 1.5, 300)
        stream[100:120, 6] = 50.0  # before the first turn
        stream[295:, 6] = 5.0
        crossing = np.flatnonzero(channels(stream, (0, 1))["pair10"] >= 2.4)[0]
        watch = Watch()
        for i, block in enumerate(stream.reshape(-1, 50, 7)):
            if i < 5:
                self.assertIsNone(watch.alert(block))
            else:
                signal = watch.alert(block)
                self.assertEqual(signal.index, crossing)
                np.testing.assert_array_equal(signal.center, stream[crossing, :3])

    def test_no_registered_truth_in_planned_track(self):
        w = Wedge(thickness=7.2, inner_x_deg=8, inner_y_deg=-20)
        path = Track(w, "along")
        left = path.pose(-1.5, 0.3)
        right = path.pose(1.5, 0.3)
        self.assertAlmostEqual((right - left)[2], 3 * w.slopes[1, 1])
        flat = Track(w, "flat")
        self.assertAlmostEqual(flat.pose(1.5, 0.0)[2], RADIUS - w.thickness)
        self.assertAlmostEqual(
            Track(w, "normal").pose(1.5, 0.0)[2], RADIUS - w.thickness
        )
        for e in [Offset(), Offset(0.5, 2), Offset(-0.5, -2)]:
            m = Mount(w, normal=True, error=e)
            np.testing.assert_array_equal(Track(m.wedge, "along").pose(-1.5, 0.3), left)

    def test_missed_side_is_selected_from_the_measured_tip(self):
        s = Wedge(thickness=8, inner_x_deg=0)
        for sign in [-1, 1]:
            path = avoid(s, np.array([0, sign * 1.4, -6.4]))
            self.assertGreater(len(path), 1)
            # The new cutting path must keep its centre out of the warned segment.
            self.assertLess(max(p[1] * sign for p in path), 0.8)
            np.testing.assert_allclose([p[0] for p in path], 0.0)
        x = avoid(Wedge(thickness=8, inner_x_deg=23), np.array([0, 0, -6.4]))
        self.assertTrue(all(p[0] < 0 for p in x))

    def test_layer_mean_does_not_use_the_entry_spike_or_look_ahead(self):
        s = Watch()
        self.assertFalse(s.faded([12.0, 12.0, 1.0, 1.0]))
        self.assertFalse(s.faded([18.0, 18.0, 0.91, 0.91]))
        self.assertTrue(s.faded([0, 0, 0.90, 0.91]))


class Score(unittest.TestCase):
    def test_exposure_after_reaching_area_is_logged_separately(self):
        m = Mount(Wedge())
        r = Recorder(m)
        pos = np.array([[0, 0, RADIUS - 6 - z] for z in [0.04, 0.29, 0.83]])
        r.append(pos, np.array([0.2, 0.4, 0.6]), np.array([1.0, 8.0, 9.0]))
        out = r.finish()
        self.assertEqual(out["first_s"], 0.2)
        self.assertEqual(out["target_s"], 0.4)
        self.assertAlmostEqual(out["peak_mm"], 0.29)
        self.assertAlmostEqual(out["end_peak_mm"], 0.83)
        self.assertEqual(out["area_mm2"], 9.0)
        self.assertTrue(out["peak_mm"] < GAP)

    def test_no_hole_is_not_a_success(self):
        r = Recorder(Mount(Wedge()))
        r.append(np.array([[0, 0, 3.0]]), np.array([0.2]), np.array([0.0]))
        self.assertIsNone(r.finish()["target_s"])
        self.assertIsNone(r.finish()["first_s"])

    def test_single_packet_restore_and_noise(self):
        m = Machine(Mount(Wedge()))
        a = Trial(m, 7)
        a.go(Motion([0, -1.5, 2.3], 4))
        b = a.fork()
        x = a.go(Motion([0, -1.5, 1.45], 1))
        y = b.go(Motion([0, -1.5, 1.45], 1))
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(
            a.world.grid.remaining_mm, b.world.grid.remaining_mm
        )
        self.assertGreater(a.world.area + np.sum(a.world.grid.layer_mm3), 0.0)
        self.assertFalse(np.shares_memory(a.world.grid.field, b.world.grid.field))
        log = Archive(7)
        s = np.zeros((50, 7))
        self.assertFalse(np.array_equal(s, log.read(s)))
        np.testing.assert_array_equal(Archive(7).read(s), Archive(7).read(s))


class Paths(unittest.TestCase):
    def test_all_controls_have_the_same_mechanical_prefix(self):
        from scripts.research.wedge_cut import compare

        w = Wedge(thickness=3.4)
        trajectories = {}

        def store(name, data):
            trajectories[name] = data

        # Full dynamics are exercised by the deterministic study runner.
        # Here use a tiny stand-in to assert the ordering and branch rules.
        from types import SimpleNamespace

        class Tiny:
            def __init__(self):
                self.tip = np.array([0.0, -1.5, 3.0])
                self.world = SimpleNamespace(case=SimpleNamespace(lamina=w))
                self.watch = Watch()
                self.signal = self.drop = None
                self.commands = 0
                self.points = []
                self.record = self

            def fork(self):
                from copy import deepcopy

                return deepcopy(self)

            def read(self):
                return np.array(self.points)

            def go(self, cmd, *, branch=None):
                self.tip = np.array(cmd.goal)
                self.commands += 1
                self.points.append(self.tip.copy())
                if (
                    self.signal is None
                    and self.tip[2] < RADIUS - w.thickness + 0.16
                    and branch
                ):
                    from scripts.research.wedge_cut import Alert

                    self.signal = Alert(self.commands, self.tip.copy())
                    branch(self)
                return [10.0] * 2 + [float(self.tip[2] + 5.0)] * 4

            def report(self, reason):
                return dict(reason=reason)

        result = compare(Tiny(), Track(w, "flat"), trace=store)
        self.assertEqual(set(result), {"plan", "flat", "mean", "alarm", "avoid"})
        a, b = trajectories["alarm"], trajectories["avoid"]
        np.testing.assert_array_equal(a, b[: len(a)])
        self.assertAlmostEqual(a[-1, 2] - a[-2, 2], 2.0)
        self.assertEqual(result["alarm"]["reason"], "pair10")
        self.assertGreater(len(b), len(a))
        self.assertEqual(result["avoid"]["reason"], "replanned")

    def test_trimmed_pass_cannot_repeat_the_estimated_point_of_perforation(self):
        for ax, ay in ((0, -25), (22, -4), (-18, 9), (0, 0)):
            w = Wedge(thickness=8, inner_x_deg=ax, inner_y_deg=ay)
            for y in [-1.5, -0.6, 0.15, 1.35]:
                p = np.array([0.03, y, -6.5])
                contact = p - RADIUS * w.normals[1]
                way = avoid(w, p)
                for a, b in zip(way, way[1:]):
                    self.assertGreater(
                        np.min(np.linalg.norm(np.linspace(a, b, 51) - contact, axis=1)),
                        RADIUS,
                    )

    def test_keep_the_original_window_when_a_robot_cuts_another_lane(self):
        world = Machine(Mount(Wedge()))
        ix = np.unravel_index(
            np.argmin((world.grid.axes[0] + 5.0 - 2) ** 2), world.grid.axes[0].shape
        )[0]
        iy = world.grid.remaining_mm.shape[1] // 2
        world.grid.remaining_mm[ix, iy] = 0.0
        self.assertAlmostEqual(world.area, world.grid.h**2)
        self.assertEqual(world.fixed_area, 0.0)
        world.grid.remaining_mm[len(world.grid.axes[0]) // 2, iy] = 0.0
        self.assertAlmostEqual(world.fixed_area, world.grid.h**2)

    def test_oblique_projected_area_in_anatomical_coordinates(self):
        tilt = Mount(
            Wedge(inner_x_deg=-25, inner_y_deg=20), normal=True, error=Offset(-0.5, 2)
        )
        world = Machine(tilt)
        grid = world.grid
        grid.remaining_mm[grid.shape[0] // 2, grid.shape[1] // 2] = 0
        self.assertAlmostEqual(
            world.fixed_area, grid.h**2 * tilt.wedge.normals[1, 2] / tilt.n[1, 2]
        )

    def test_changing_lanes_requires_a_new_entry_from_above_the_surface(self):
        from scripts.research.wedge_cut import route

        w = Wedge(thickness=10, inner_x_deg=23)
        alert = np.array([0.0, 1.4, -8.3])
        tip = alert + [0, 0, 2.0]
        path = avoid(w, alert)
        moves = list(route(w, tip, path))
        self.assertGreater(len(moves), 20)
        np.testing.assert_allclose(moves[0].goal[:2], tip[:2])
        self.assertGreater(moves[0].goal[2], RADIUS)
        self.assertGreater(moves[1].goal[2], RADIUS)
        np.testing.assert_allclose(moves[1].goal[:2], path[0][:2])
        before = moves[-len(path) - 1].goal
        self.assertAlmostEqual(before[2] - path[0][2], 0.75)
        self.assertTrue(
            all(
                math.dist(a.goal[:2], b.goal[:2]) < 0.5
                or a.goal[2] > RADIUS
                or abs(a.goal[0] - b.goal[0]) < 0.01
                for a, b in zip(moves, moves[1:])
            )
        )

    def test_shaft_sweeps_a_hole_in_the_actual_residual_field(self):
        from scripts.research.wedge_pose import stem_blocked
        from drillbench.studio.lamina import TOP

        world = Machine(Mount(Wedge()))
        g = world.grid
        x, y = g.axes[:2]
        # A centred pre-drilled cylindrical bore.
        bore = np.hypot(x[:, None] - TOP[0], y[None, :] - TOP[1]) <= RADIUS
        g.wear[bore] = 1.0
        g.field[bore] = 0.0
        axis = np.array([0.0, 0.0, -1.0])
        self.assertFalse(stem_blocked(g, TOP + [0.4, 0, -4], axis))
        self.assertTrue(stem_blocked(g, TOP + [1.25, 0, -4], axis))
        self.assertFalse(stem_blocked(g, TOP + [1.25, 0, 1], axis))
        self.assertTrue(
            stem_blocked(
                g, TOP + [0, 0, -4], np.array([-0.32, 0.0, -((1 - 0.32**2) ** 0.5)])
            )
        )
