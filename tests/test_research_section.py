"""Continuously sampled cut planes, tool-tip alignment and simulated overlays."""

from base64 import b64decode
import unittest

import numpy as np

from drillbench.atlas.network import DX, ORIGIN
from drillbench.atlas.scans import ZERO
from drillbench.spine.anatomy import LO, STEP
from drillbench.studio.core import Runtime
from drillbench.studio.rig import Rig
from drillbench.studio.section import plane_at, fields, attenuation


class Sections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Runtime()
        cls.project = cls.e.open("005", "rig_heat", 0, rig=Rig())

    def test_section_in_fixture_mm_and_interpolation(self):
        a = np.moveaxis(np.indices((7, 3, 5)), 0, -1)
        lattice = a @ np.array([3.0, 10.0, 9.0])
        np.testing.assert_allclose(
            plane_at(lattice, -3.25, -4, 0.5),
            3 * a[:, 0, :, 0] + 15 + 9 * a[:, 0, :, 2],
        )
        self.assertTrue(np.all(plane_at(lattice, -5, -4, 0.5) == 0))
        self.assertTrue(np.all(plane_at(lattice, -0.1, -4, 0.5) == 0))
        np.testing.assert_equal(plane_at(lattice, -3, -4, 0.5), lattice[:, -1])
        b = self.e.lab.get("005").b
        y = -7.14
        ct = attenuation(b, y)
        a = np.frombuffer(b64decode(ct["pixels"]), dtype="u1").reshape(
            ct["height"], ct["width"]
        )
        np.testing.assert_equal(ct["origin_mm"], (-ZERO[[0, 2]]).tolist())
        self.assertEqual(ct["step_mm"], 1)
        self.assertEqual(a.shape, b.hu.shape[::2][::-1])
        x, z = np.argwhere((b.labels[:, 68] == 23) & (b.labels[:, 69] == 23))[0]
        expected = 0.14 * b.hu[x, 68, z] + 0.86 * b.hu[x, 69, z]
        self.assertEqual(a[z, x], round(np.clip((expected + 100) * 255 / 1300, 0, 255)))
        self.assertEqual(a[0, 0], 0)

    def test_actual_dynamic_state_not_geometry_cache(self):
        before = self.e.trace(self.project, 0)
        world = self.e.seek(self.project, 0, 87)
        state = fields(world)
        self.assertAlmostEqual(state["y_mm"], before[87]["y"])
        self.assertAlmostEqual(state["flow_au_s"], before[87]["leak"])
        self.assertEqual(len(state["vessels"]), 25)
        self.assertEqual(len(state["edges"]), 24)
        self.assertEqual(
            sum(v[3] for v in state["vessels"]), int(world.network.broken.sum())
        )
        self.assertTrue(any(v[4] > 0.8 and v[3] for v in state["vessels"]))
        goal = state["goal"]
        vox = np.frombuffer(b64decode(goal["ijk_live"]), dtype="u1").reshape(-1, 4)
        np.testing.assert_equal(vox[:, :3], np.argwhere(world.bone.goal))
        np.testing.assert_equal(vox[:, 3], world.stock.field[world.bone.goal] >= 0.5)
        np.testing.assert_equal(goal["origin_mm"], LO.tolist())
        self.assertEqual(goal["step_mm"], STEP)
        self.assertEqual(
            np.count_nonzero(vox[:, 3]), world.bone.goal.sum() - world.stock.hit
        )
        heat = state["heat"]
        tex = np.frombuffer(b64decode(heat["pixels"]), dtype="<f").reshape(
            heat["height"], heat["width"]
        )
        truth = plane_at(world.network.temp, world.arm.tip[1], ORIGIN[1], DX)
        np.testing.assert_allclose(tex, truth.T, atol=1e-6)
        self.assertGreater(tex.max(), 1)
        samples = np.frombuffer(
            b64decode(state["xyz_mass_kind_radius"]), dtype="<f"
        ).reshape(-1, 6)
        np.testing.assert_allclose(
            samples, world.network.flow.parcels[:, [0, 1, 2, 7, 8, 9]], rtol=1e-6
        )
        self.assertGreater(len(samples), 100)
        cold = fields(self.e.seek(self.project, 0, 0))
        self.assertEqual(cold["flow_au_s"], 0)
        self.assertFalse(cold["xyz_mass_kind_radius"])
        self.assertFalse(cold["heat"])
        self.assertEqual(before, self.e.trace(self.project, 0))
