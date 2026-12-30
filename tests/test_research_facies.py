"""The drawn bone keeps the numbers of the cutting model and touches nothing else."""

import base64
import unittest
from types import SimpleNamespace

import numpy as np

from drillbench.scope.optics import FOCAL, Scope, project
from drillbench.studio.cloud import DEPOSITED, MARROW, MINERAL
from drillbench.studio.facies import BONE, STRUT_MM, dress, lattice, powder, struts
from drillbench.studio.lamina import Lamina, TOP
from drillbench.studio.rig import instruments
from drillbench.transfer.scene import combine, part

LAMINA = Lamina()


def slab(z, half=9.0, cells=24):
    """A flat piece of bone surface facing the lens at height z."""
    n = cells + 1
    x, y = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
    v = np.stack([x.ravel(), y.ravel(), np.full(n * n, z)], axis=1) + TOP
    a = (np.arange(cells)[:, None] * n + np.arange(cells)).ravel()
    corners = (a, a + 1, a + n), (a + 1, a + n + 1, a + n)
    f = np.vstack([np.stack(c, axis=1) for c in corners])
    return part(v, f, np.full(len(f), BONE[0]))


class Net(unittest.TestCase):
    def test_share_of_bone_and_strut_width_are_those_of_the_cutting_model(self):
        rng = np.random.default_rng(5)
        points = rng.uniform(-20.0, 20.0, (200_000, 3))
        share = (struts(points) < 0.0).mean()
        self.assertAlmostEqual(share, LAMINA.fraction, delta=0.015)
        # Straight lines through the net give its surface per volume.
        start = rng.uniform(-20.0, 20.0, (300, 3))
        way = rng.normal(size=(300, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        length = np.linspace(0.0, 30.0, 6001)
        line = start[:, None] + way[:, None] * length[None, :, None]
        inside = struts(line.reshape(-1, 3)).reshape(300, -1) < 0.0
        surface = 2.0 * np.abs(np.diff(inside.astype(int), axis=1)).sum() / (300 * 30.0)
        # A net of plates only would be 2 V/S thick, one of rods only 4 V/S.
        self.assertLess(2.0 * inside.mean() / surface, STRUT_MM)
        self.assertGreater(4.0 * inside.mean() / surface, STRUT_MM)

    def test_net_is_fixed_in_space(self):
        p = np.random.default_rng(6).uniform(-5.0, 5.0, (500, 3))
        np.testing.assert_array_equal(struts(p), struts(p))

    def test_browser_gets_the_same_net_for_the_whole_spongy_layer(self):
        low, high = TOP + [-4.7, -5.7, -6.5], TOP + [4.7, 5.7, 0.8]
        net = lattice(LAMINA, tuple(low), tuple(high))
        nx, ny, nz = net["shape"]
        level = np.frombuffer(base64.b64decode(net["gaps"]), "u1").reshape(nz, ny, nx)
        a, b = net["range_mm"]
        rng = np.random.default_rng(8)
        at = np.stack([rng.integers(0, n, 4000) for n in (nx, ny, nz)], axis=1)
        points = np.array(net["origin_mm"]) + at * net["step_mm"]
        gap = np.clip(struts(points - TOP), a, b)
        sent = a + level[at[:, 2], at[:, 1], at[:, 0]] / 255 * (b - a)
        np.testing.assert_allclose(sent, gap, atol=(b - a) / 500)
        end = np.array(net["origin_mm"]) + (np.array(net["shape"]) - 1) * net["step_mm"]
        self.assertTrue(np.all(end[:2] >= high[:2]))
        self.assertLessEqual(net["origin_mm"][2], TOP[2] - 6.0 + LAMINA.shell)
        self.assertGreaterEqual(end[2], TOP[2] - LAMINA.shell)


class Picture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope = Scope(material=False)
        cls.tip = TOP + np.array([0.0, 0.0, 6.0])

    def draw(self, z, *, turning=True, dust=None, tool=True):
        parts = [slab(z)]
        if tool:
            flip = np.diag([1.0, -1.0, -1.0])
            parts += [
                (v @ flip.T + self.tip, f, n @ flip.T, tags)
                for v, f, n, tags in instruments("drill", 1.65, 1.0, 37.0)
            ]
        scene = combine(parts)
        rgb, depth, tags = self.scope.render(scene, self.tip, 0.0, float(turning))
        keep = rgb.copy(), tags.copy(), scene[0].copy()
        out = dress(
            rgb,
            tags,
            scene,
            self.scope.device,
            tip=self.tip,
            axis=(0.0, 0.0, -1.0),
            radius=1.65,
            lamina=LAMINA,
            turning=turning,
            dust=dust,
        )
        for before, after in zip(keep, (rgb, tags, scene[0]), strict=True):
            np.testing.assert_array_equal(before, after)
        return rgb, out, tags

    def test_only_bone_and_a_turning_burr_change(self):
        for turning in (True, False):
            rgb, out, tags = self.draw(0.0, turning=turning)
            mine = np.isin(tags, BONE) | (turning & (tags == 91))
            self.assertGreater((tags == 91).sum(), 2000)
            np.testing.assert_array_equal(out[~mine], rgb[~mine])
            self.assertGreater(abs(out - rgb)[mine].mean(), 0.01)
            self.assertTrue(np.isfinite(out).all())

    def test_marrow_shows_only_at_the_depth_of_the_spongy_layer(self):
        red = {}
        for z in (-0.4, -3.0, -5.6):
            _, out, tags = self.draw(z, tool=False)
            bone = out[np.isin(tags, BONE)]
            red[z] = bone[:, 0].mean() / bone[:, 2].mean()
            if z == -3.0:
                self.assertGreater(bone[:, 0].std() / bone[:, 0].mean(), 0.08)
        self.assertGreater(red[-3.0], 1.3 * red[-0.4])
        self.assertAlmostEqual(red[-0.4], red[-5.6], delta=0.05)

    def test_powder_lies_where_it_settled(self):
        rng = np.random.default_rng(2)
        n = 4000
        xyz = np.column_stack([rng.normal([-3.0, 2.0], 0.5, (n, 2)), np.zeros(n)])
        source = SimpleNamespace(
            phase=np.full(n, MINERAL),
            volume_mm3=np.full(n, 6.0e-5),
            diameter_mm=np.full(n, 0.05),
        )
        snap = SimpleNamespace(
            ids=np.arange(n), xyz=xyz.astype(np.float32), status=np.full(n, DEPOSITED)
        )
        dust = powder(source, snap, self.scope.device)
        cell = 0.2**3
        self.assertAlmostEqual(
            float(dust.numpy().sum()) * cell, n * 1.5 * 6.0e-5 / 0.05, delta=0.01
        )
        _, clean, tags = self.draw(0.0, tool=False)
        _, dusty, _ = self.draw(0.0, tool=False, dust=dust)
        moved = np.argwhere(abs(dusty - clean).max(axis=2) > 0.02)
        self.assertGreater(len(moved), 500)
        uv, z = project(TOP + np.array([[-3.0, 2.0, 0.0]]))
        miss = np.linalg.norm(moved[:, ::-1] - uv[0], axis=1) * z[0] / FOCAL
        self.assertLess(np.quantile(miss, 0.99), 3.0)
        for _ in range(3):
            again = powder(source, snap, self.scope.device)
            np.testing.assert_array_equal(again.numpy(), dust.numpy())
        source.phase[:] = MARROW
        self.assertEqual(
            float(powder(source, snap, self.scope.device).numpy().sum()), 0.0
        )


if __name__ == "__main__":
    unittest.main()
