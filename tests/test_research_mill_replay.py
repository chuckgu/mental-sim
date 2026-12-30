"""Replay cannot substitute a planned tip, a CT, or a static starting mesh."""

import json
import unittest
from io import BytesIO
from types import SimpleNamespace

import numpy as np

from drillbench.studio.burr import FLUTED, STILL_RPM
from drillbench.studio.lamina import Experiment
from drillbench.studio.sweep import simulate
from drillbench.studio.serve import pack
from drillbench.studio.mill_replay import Replay, Trials


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial = simulate(Experiment(width=0))
        cls.replay = Replay(cls.trial)

    def test_streams_reference_one_physical_run(self):
        r = self.trial
        overview = json.loads(pack(self.replay.overview))
        frames = overview["trace"]
        self.assertEqual(len(frames), len(r.frames))
        self.assertEqual(frames[0]["time_s"], 0)
        self.assertEqual(frames[0]["removed_mm3"], 0)
        self.assertEqual(frames[-1]["time_s"], r.summary["elapsed_s"])
        self.assertAlmostEqual(frames[-1]["removed_mm3"], r.summary["removed_mm3"])
        through = next(e for e in overview["events"] if e["kind"] == "through")
        self.assertEqual(through["time_s"], r.summary["through_s"])
        self.assertGreaterEqual(frames[through["frame"]]["time_s"], through["time_s"])
        self.assertEqual(max(overview["signals"]["load_n"]), r.summary["peak_force_n"])
        for i in range(1, len(frames), 8):
            sample = r.samples[r.frames[i].tick - 1]
            self.assertEqual(frames[i]["load_n"], sample["load_n"])
            np.testing.assert_array_equal(frames[i]["tip_mm"], sample["tip_mm"])

    def test_geometry_layers_emissions_and_scope(self):
        import cv2
        import base64
        from drillbench.scope.optics import Scope

        scope = Scope(material=False)
        frames = [
            json.loads(pack(self.replay.frame(i, scope)))
            for i in (0, 6, 33, len(self.trial.frames) - 1)
        ]
        first, later, middle, last = frames
        self.assertTrue(first["milling"])
        self.assertEqual(first["grains"], [])
        self.assertGreater(len(later["grains"]) + len(middle["grains"]), 0)
        self.assertEqual(last["grains"], [])
        self.assertNotEqual(first["geo"], last["geo"])
        self.assertEqual({23, 25, 26}, {g["tag"] for g in first["geo"]})
        self.assertNotEqual(
            first["fields"]["ct"]["pixels"], last["fields"]["ct"]["pixels"]
        )
        self.assertNotEqual(first["section"], last["section"])
        self.assertNotEqual(first["scope"], last["scope"])
        for f in frames:
            for key in ("section", "scope"):
                image = cv2.imdecode(np.frombuffer(base64.b64decode(f[key]), "u1"), 1)
                self.assertGreater(image.std(), 5.0)
            self.assertEqual(f["fields"]["y_mm"], f["stats"]["y"])
        np.testing.assert_array_equal(last["pose"], self.trial.frames[-1].pose)

    def test_flutes_are_drawn_at_rest_and_change_no_measurement(self):
        seen, shank = [], []

        def render(buffers, tip, *_):
            v, faces, _, tags = buffers
            seen.append(set(np.unique(tags).tolist()))
            shank.append(v[faces[tags == 92]].mean(axis=(0, 1)) - tip)
            empty = np.zeros((720, 720), np.float32)
            return np.zeros((720, 720, 3), np.float32), empty, empty.astype("u1")

        scope = SimpleNamespace(device=None, render=render)
        replay = Replay(self.trial)
        row = replay.overview["trace"][6]
        self.assertGreater(row["rpm"], STILL_RPM)
        turning = json.loads(pack(replay.frame(6, scope)))
        replay.frames.clear()
        row["rpm"] = 0.0
        still = json.loads(pack(replay.frame(6, scope)))
        self.assertTrue(91 in seen[0] and FLUTED not in seen[0])
        self.assertTrue(FLUTED in seen[1] and 91 not in seen[1])
        self.assertEqual(replay.overview["burr"]["tag"], FLUTED)
        # The painted highlight turns about the real axis, from shank to tip.
        axis = replay.painter(self.trial.frames[6], None, row).keywords["axis"]
        away = shank[0] / np.linalg.norm(shank[0])
        np.testing.assert_allclose(axis, -away, atol=1e-3)
        self.assertEqual(still["stats"].pop("rpm"), 0.0)
        self.assertEqual(turning["stats"].pop("rpm"), 80000.0)
        for key in ("stats", "fields", "section", "geo", "grains", "pose"):
            self.assertEqual(turning[key], still[key], key)

    def test_contact_before_open_endpoint_in_any_direction(self):
        from drillbench.studio.mill_replay import stop_at_bone

        # Solid slab at x=3. Both endpoints are in a void.
        field = np.zeros((8, 8, 8), dtype="f")
        field[3] = 1
        positions = np.array(
            [[1.0, 3.0, 4.0], [5.0, 3.0, 4.0], [3.0, 2.0, 4.0], [1.0, 5.0, 4.0]]
        )
        velocities = np.array(
            [
                [500.0, 0.0, 0.0],
                [-500.0, 0.0, 0.0],
                [200.0, 0.0, 0.0],
                [0.0, 10.0, 10.0],
            ]
        )
        times, shown = stop_at_bone(
            field, np.zeros(3), 1.0, positions, velocities, np.full(4, 0.01)
        )
        np.testing.assert_array_equal(shown, [True, True, False, True])
        self.assertAlmostEqual(times[0], 0.003, places=6)
        self.assertAlmostEqual(times[1], 0.003, places=6)
        self.assertEqual(times[3], 0.01)

    def test_every_visible_marker_has_a_clear_ray_from_its_release(self):
        from scipy.ndimage import map_coordinates
        from drillbench.studio.mill_replay import marker_paths

        r = self.trial
        g = r.world.grid
        origin = np.array([a[0] for a in g.axes])
        seen = 0
        for f in r.frames[1:]:
            points, p, dt = marker_paths(r, f, r.samples["tip_mm"][f.tick - 1])
            seen += len(points)
            if not len(points):
                continue
            t = dt[:, None, None] * np.linspace(0, 1, 257)[None, :, None]
            path = p["position_mm"][:, None, :] + p["velocity_mm_s"][:, None, :] * t
            path[:, :, 2] -= 4905 * t[:, :, 0] ** 2
            np.testing.assert_allclose(path[:, -1], points[:, :3], atol=1.0e-10)
            values = map_coordinates(
                f.field,
                ((path - origin) / g.h).transpose(2, 0, 1),
                order=1,
                mode="constant",
            )
            self.assertLess(float(values.max()), 0.5)
        self.assertGreater(seen, 0)

    def test_request_is_bounded_and_export_matches(self):
        bank = Trials()
        bank.cache["narrow"] = self.replay
        for bad in (
            dict(op="mill", preset="private"),
            dict(op="mill", preset="narrow", path="x"),
            dict(op="mill-frame", preset="narrow", tick=True),
            dict(op="mill-frame", preset="narrow", tick=-1),
            dict(op="mill-frame", preset="narrow", tick=99999),
        ):
            with self.assertRaises(ValueError):
                bank.request(bad)
        with np.load(
            BytesIO(bank.request(dict(op="mill-data", preset="narrow"))),
            allow_pickle=False,
        ) as d:
            np.testing.assert_array_equal(d["samples"], self.trial.samples)
            np.testing.assert_array_equal(d["parcels"], self.trial.parcels)
        self.assertEqual(
            bank.request(dict(op="mill", preset="narrow"))["summary"],
            self.trial.summary,
        )
