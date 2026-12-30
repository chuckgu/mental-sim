"""Conservation and geometric controls for the MAC solve."""

import unittest
import numpy as np
from drillbench.studio.current import Chamber, Boundary, Fluid, STOCK, BURR, TUBE, FREE


class CurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Chamber(pitch=2 / 3)
        cls.flow = Fluid(cls.box)
        cls.floor = cls.box.xyz[2] < 0
        cls.floor = np.broadcast_to(cls.floor, cls.box.shape).copy()

    def solve(self, floor, **kw):
        self.flow.update(floor, Boundary(**kw), reset=True)
        return self.flow.check()

    def test_face_flux_and_no_penetration(self):
        q = self.solve(
            self.floor,
            tip=(0.0, 0.0, 1.65),
            rpm=80000.0,
            mouth=(3.0, 0.0, 1.0),
            suction=120.0,
        )
        self.assertAlmostEqual(q.inlet, 170.0, delta=0.0001)
        self.assertAlmostEqual(q.portal, 50.0, delta=0.0001)
        self.assertAlmostEqual(q.suction, 120.0, delta=0.0001)
        self.assertLess(q.relative, 1.0e-6)
        self.assertLess(q.peak_divergence, 1.0)
        self.assertEqual(q.wall_leak, 0.0)
        kind = self.flow.kind.numpy()
        for code in (STOCK, BURR, TUBE, FREE):
            self.assertTrue((kind == code).any())

    def test_erosion_opens_flow_and_rotation_changes_it(self):
        x, y, z = self.box.xyz
        floor = self.floor & (z >= -3.0)
        mask = (x * x + y * y < 3.0) & (z < 0.0) & (z >= -3.0)
        self.solve(floor)
        v0 = self.flow.velocity.numpy().copy()
        self.solve(floor & ~mask)
        v1 = self.flow.velocity.numpy().copy()
        self.assertLess(np.max(abs(v0[mask])), 1e-6)
        self.assertGreater(np.max(abs(v1[mask])), 1.0)
        self.solve(floor & ~mask, rpm=80000.0)
        v2 = self.flow.velocity.numpy().copy()
        self.assertGreater(np.linalg.norm(v2 - v1), 10.0)

    def test_no_source_no_motion(self):
        self.solve(self.floor, irrigation=0.0)
        self.assertEqual(np.max(abs(self.flow.velocity.numpy())), 0.0)

    def test_reject_disconnected_mouth_and_excess_extraction(self):
        with self.assertRaises(ValueError):
            Boundary(suction=180.0, mouth=(2.5, 1.0, 1.0))
        with self.assertRaises(ValueError):
            self.solve(self.floor, suction=60.0, mouth=(3.0, 1.0, -1.0))

    def test_disconnected_changing_pocket(self):
        # A disconnected Neumann component has a free additive constant.
        # Deliberately seed a large gauge and reopen a neighbouring cell.
        x, y, z = self.box.xyz
        small = (
            self.floor & (abs(x - 1.9) < 0.85) & (abs(y) < 0.55) & (abs(z + 1.0) < 0.55)
        )
        floor = self.floor & ~small
        bc = Boundary(tip=(0.0, 0.0, 0.3), rpm=80000.0)
        self.flow.update(floor, bc, reset=True)
        p = self.flow.phi.numpy().copy()
        p[small] += 1.0e8
        self.flow.phi.assign(p)
        floor = floor & ~(
            (abs(x - 2.3) < 0.7) & (abs(y - 0.9) < 0.5) & (abs(z + 1.0) < 0.5)
        )
        self.flow.update(floor, bc)
        result = self.flow.check()
        self.assertLessEqual(result.peak_divergence, 1.0)
        self.assertEqual(result.wall_leak, 0.0)
        np.testing.assert_allclose(
            self.flow.flux, [result.inlet, result.portal, result.suction], atol=1.0e-10
        )
