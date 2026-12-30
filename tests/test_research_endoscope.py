"""The lit endoscope picture: right geometry and light, and no part in any result."""

import json
import unittest
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from drillbench.engine import wp
from drillbench.scope.optics import APERTURE, CAM, Scope, project
from drillbench.studio import endoscope, veil
from drillbench.studio.burr import fluted
from drillbench.studio.cloud import DEPOSITED, MARROW, MINERAL, SUSPENDED
from drillbench.studio.embed import GAPS, HALF, Phantom
from drillbench.studio.lamina import TOP, Experiment, Lamina
from drillbench.studio.mill_replay import Replay
from drillbench.studio.rig import instruments, shaft_radius
from drillbench.studio.serve import pack
from drillbench.studio.sweep import simulate
from drillbench.transfer.scene import combine, part

RADIUS = 1.65
MILL = SimpleNamespace(radius=RADIUS, burr="fluted", edges=8)
MIDDLE = np.s_[300:420, 300:420]


def slab(lower=0.0, tag=23):
    box = trimesh.creation.box((40.0, 40.0, 4.0))
    box.apply_translation(TOP - [0.0, 0.0, 2.0 + lower])
    return part(box.vertices, box.faces, tag)


def packets(xyz, status=SUSPENDED, d=0.02, volume=1e-5):
    n = len(xyz)
    source = SimpleNamespace(
        diameter_mm=np.full(n, d),
        volume_mm3=np.full(n, volume),
        phase=np.full(n, MINERAL),
    )
    snap = SimpleNamespace(
        ids=np.arange(n), xyz=np.asarray(xyz, np.float32), status=np.full(n, status)
    )
    return source, snap


class LightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lens = endoscope.Lens()
        cls.head = fluted(RADIUS, 8, shaft_radius(RADIUS))
        cls.shaft = instruments("drill", RADIUS, 1.0, 37.0)[1]
        cls.turn = Rotation.from_euler("xy", [18, 35], degrees=True).as_matrix()

    def scene(self, tip=(0.0, 0.0, 40.0), rot=None, turning=False):
        return dict(
            tip=TOP + np.array(tip),
            rot=self.turn if rot is None else rot,
            mill=MILL,
            turning=turning,
            lamina=Lamina(),
        )

    def linear(self, parts, effort=1, **scene):
        with wp.ScopedDevice(self.lens.device):
            g, alive = self.lens.stage(parts, self.head, **self.scene(**scene))
            out = endoscope.expose(g, effort)
            del alive
        return out

    def tools(self, tip, rot):
        v, f, n, tags = self.shaft
        return v @ rot.T + TOP + tip, f, n @ rot.T, tags

    def test_the_view_is_that_of_the_calibrated_camera(self):
        tip = np.array([0.5, -0.4, 2.2])
        shaft = self.tools(tip, self.turn)
        _, depth = self.linear([slab(), shaft], tip=tip)
        v, f, n, tags = self.head
        head = (v @ self.turn.T + TOP + tip, f, n @ self.turn.T, tags)
        old = Scope(material=False)
        _, expected, _ = old.render(combine([slab(), head, shaft]), TOP + tip, 0.0, 0.0)
        error = np.abs(depth - expected)[APERTURE]
        self.assertGreater(np.mean(error < 0.01), 0.995)
        self.assertGreater(np.ptp(depth[APERTURE]), 3.0)
        points = TOP + np.array([[0.0, 0.0, 0.0], [2.0, -3.0, 1.0], [-3.5, 2.5, -2.0]])
        for a, b in zip(endoscope.project(points), project(points), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9)

    def test_a_near_lens_sees_a_point_where_it_draws_it(self):
        camera = endoscope.near()
        lens = endoscope.Lens(camera=camera)
        spot = trimesh.creation.icosphere(3, 0.25)
        spot.apply_translation(TOP + [2.0, 1.0, 0.0])
        with wp.ScopedDevice(lens.device):
            parts = [part(spot.vertices, spot.faces, 23)]
            g, alive = lens.stage(parts, self.head, **self.scene())
            _, depth = endoscope.expose(g)
            del alive
        y, x = np.nonzero(depth)
        uv, z = endoscope.project(TOP + np.array([[2.0, 1.0, 0.0]]), camera)
        np.testing.assert_allclose([x.mean(), y.mean()], uv[0], atol=1.0)
        self.assertAlmostEqual(depth[depth > 0].min(), z[0] - 0.25, delta=0.03)

    def test_light_falls_with_the_square_of_the_distance(self):
        near = self.linear([slab(0.0, 46)])
        far = self.linear([slab(6.0, 46)])
        light = [x[0][MIDDLE].mean() for x in (near, far)]
        depth = [x[1][MIDDLE].mean() for x in (near, far)]
        self.assertAlmostEqual(
            light[1] / light[0], (depth[0] / depth[1]) ** 2, delta=0.05
        )

    def test_a_tool_shades_what_lies_behind_it(self):
        # The lamp is a ring round the lens, so little of a shade is in view
        # until the tool is well above the floor.
        clear, empty = self.linear([slab()])
        tip = np.array([0.0, 0.0, 7.0])
        shaft = self.tools(tip, self.turn)
        shaded, depth = self.linear([slab(), shaft], tip=tip)
        floor = APERTURE & (np.abs(depth - empty) < 1e-3)
        ratio = shaded.mean(axis=2)[floor] / clear.mean(axis=2)[floor]
        self.assertLess(np.percentile(ratio, 1), 0.6)
        self.assertAlmostEqual(np.median(ratio), 1.0, delta=0.05)

    def test_only_a_turning_burr_loses_its_angle(self):
        tip = np.array([0.0, 0.0, 1.7])
        other = self.turn @ Rotation.from_euler("z", 17, degrees=True).as_matrix()
        uv = project(TOP + tip[None])[0][0].astype(int)
        box = np.s_[uv[1] - 60 : uv[1] + 60, uv[0] - 60 : uv[0] + 60]

        def change(turning, effort):
            a, b = (
                self.linear([slab()], effort, tip=tip, rot=r, turning=turning)[0]
                for r in (self.turn, other)
            )
            return np.abs(a[box] - b[box]).mean() / a[box].mean()

        self.assertGreater(change(False, 4), 0.5)
        # What is left while it turns comes from the number of rays.
        self.assertLess(change(True, 1), 0.05)
        self.assertLess(change(True, 4), 0.01)

    def test_same_state_same_bytes_and_clear_water_changes_nothing(self):
        view = self.scene(tip=(0.0, 0.0, 1.7))
        dry, _ = self.lens.picture([slab()], self.head, **view)
        empty = packets(np.zeros((0, 3)))
        for water in (None, empty):
            again, _ = self.lens.picture([slab()], self.head, water=water, **view)
            np.testing.assert_array_equal(again, dry)
        self.assertEqual(dry.shape, (720, 720, 3))
        self.assertTrue((dry[~APERTURE] == 0).all())

    def test_haze_is_what_the_meter_counts(self):
        rng = np.random.default_rng(4)
        source, snap = packets(rng.uniform(-7.5, 7.5, (40000, 3)), volume=4e-5)
        depth = np.full((720, 720), 25.0, np.float32)
        with wp.ScopedDevice(self.lens.device):
            g, alive = self.lens.stage([slab()], self.head, **self.scene())
            tau, length, glow = endoscope.soak(g, source, snap, depth)
            del alive
        expected = veil.look(source, snap.ids, snap.xyz, depth, self.lens.device)[0]
        self.assertGreater(expected[MIDDLE].mean(), 0.3)
        np.testing.assert_allclose(tau[APERTURE], expected[APERTURE], atol=2e-4)
        self.assertEqual(float(length.max()), 0.0)
        # Haze hides detail and adds its own light.
        view = self.scene()
        clear, _ = self.lens.picture([slab()], self.head, **view)
        hazy, _ = self.lens.picture([slab()], self.head, water=(source, snap), **view)
        detail = [
            np.abs(np.diff(x[MIDDLE].astype(float), axis=1)).mean()
            for x in (clear, hazy)
        ]
        self.assertLess(detail[1], 0.8 * detail[0])
        self.assertGreater(glow[MIDDLE].min(), 0.0)

    def test_a_chip_is_drawn_where_it_lies(self):
        spot = np.array([[1.0, -1.0, 0.3]])
        water = packets(spot, DEPOSITED, d=0.6, volume=np.pi / 6 * 0.6**3 * 1.001)
        view = self.scene()
        floor = [slab(0.0, 47)]
        clear, before = self.lens.picture(floor, self.head, **view)
        with_chip, after = self.lens.picture(floor, self.head, water=water, **view)
        moved = np.argwhere(after < before - 0.05)
        uv = project(TOP + spot)[0][0]
        self.assertLess(np.abs(moved.mean(axis=0)[::-1] - uv).max(), 12.0)
        y, x = moved.mean(axis=0).astype(int)
        self.assertGreater(int(with_chip[y, x].sum()), int(clear[y, x].sum()) + 60)

    def test_a_drop_of_fat_shows_the_scene_turned_round(self):
        at = np.array([[0.0, 0.0, 4.0]])
        source, snap = packets(at, d=0.8, volume=np.pi / 6 * 0.8**3 * 1.001)
        source.phase[:] = MARROW
        args = source, snap.ids, snap.xyz, snap.status, 0.0
        # `pieces` moves a drop within its cell. Take the place from there.
        u, v = project(veil.pieces(*args)[0])[0][0]
        depth = np.full((720, 720), 25.0, np.float32)
        light = np.full((720, 720, 3), 0.05, np.float32)
        light[:, round(u) :] = 0.8  # dark on the left, bright on the right
        with wp.ScopedDevice(self.lens.device):
            g, alive = self.lens.stage([slab()], self.head, **self.scene())
            out, near = endoscope.specks(g, light, depth, *args)
            same, _ = endoscope.specks(g, np.full_like(light, 0.5), depth, *args)
            del alive
        y, x = np.nonzero(near < 24.0)
        np.testing.assert_allclose([x.mean(), y.mean()], [u, v], atol=1.0)
        r = 0.7 * (x.max() - u)
        left, right = (out[int(v), int(u + k * r)].mean() for k in (-1, 1))
        self.assertGreater(left, 3.0 * right)
        # It is clear: in front of an even wall there is little to see.
        drop = same[near < 24.0].mean(axis=1)
        self.assertLess(abs(np.median(drop) / 0.5 - 1.0), 0.25)


class SceneTest(unittest.TestCase):
    def test_no_gap_is_left_below_the_bone(self):
        for below in GAPS:
            phantom = Phantom(6.0, below)
            rim, floor = phantom.scene()
            old = phantom.parts()
            for a, b in zip(rim, old[0], strict=True):
                np.testing.assert_array_equal(a, b)
            v = floor[0] - TOP
            out = np.maximum(abs(v[:, 0]) - HALF[0], abs(v[:, 1]) - HALF[1]) + 1.0
            np.testing.assert_allclose(v[out < -0.61, 2], -phantom.floor_mm, atol=1e-9)
            used = np.unique(floor[1])
            edge = used[out[used] > 0.0]
            self.assertGreater(v[edge, 2].min(), -phantom.thickness_mm)

    def test_a_replay_changes_only_its_picture(self):
        trial = simulate(Experiment(width=0))
        scopes = Scope(material=False), endoscope.Lens()
        packs = []
        for scope in scopes:
            replay = Replay(trial)
            packs.append([json.loads(pack(replay.frame(i, scope))) for i in (0, 20)])
        for old, new in zip(*packs, strict=True):
            self.assertNotEqual(old.pop("scope"), new.pop("scope"))
            self.assertEqual(old, new)


if __name__ == "__main__":
    unittest.main()
