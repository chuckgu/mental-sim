"""Finite gap hydraulics meet actual liquid / instrument faces."""

from unittest import TestCase
import numpy as np


class Ports(TestCase):
    def tube(self, n, open_end):
        from drillbench.studio.current import Chamber, FREE, STOCK, WALL, TUBE, OUTER

        b = Chamber(pitch=1 / n)
        x, y, z = b.xyz
        kind = np.full(b.shape, FREE, np.int32)
        kind[(x * x + y * y < OUTER**2) & (z >= 0.0)] = TUBE
        if not open_end:
            kind[:, :, z.ravel() < 0.0] = STOCK
        for d in (0, 1, 2):
            np.swapaxes(kind, 0, d)[[0, -1]] = WALL
        return kind, b

    def test_signed_neighbors_and_positive_partition(self):
        from drillbench.studio.lip_ports import routing
        from drillbench.studio.current import FREE, TUBE

        for n in (3, 6):
            for free in (True, False):
                k, b = self.tube(n, free)
                a = routing(k, b, 0.0, 64)
                self.assertGreater(len(a.index), 0)
                self.assertEqual(len(np.unique(a.index, axis=0)), len(a.index))
                for (i, j, z, d), sign in zip(a.index, a.sign, strict=True):
                    q = [i, j, z]
                    q[d] += 1
                    low = k[i, j, z]
                    high = k[tuple(q)]
                    self.assertEqual(
                        (low, high), (FREE, TUBE) if sign == 1 else (TUBE, FREE)
                    )
                self.assertTrue((a.fraction >= 0.0).all())
                np.testing.assert_allclose(a.fraction.sum(0), 1.0, atol=1e-12)
                varying = np.sin(np.arange(64) * 0.2) ** 2
                rates = a.weights(varying)
                self.assertAlmostEqual(rates.sum(), 1.0)
                self.assertGreaterEqual(rates.min(), 0.0)
                self.assertEqual(a.weights(np.zeros(64)).sum(), 0.0)
                self.assertEqual(a.side_share(np.ones(64)), 0.0 if free else 1.0)
                self.assertLessEqual(a.max_offset_mm, 2.0 * b.pitch)

    def test_unresolved_gap_keeps_the_open_sector_on_the_correct_side(self):
        from drillbench.studio.lip_ports import routing

        for n in (3, 6):
            k, b = self.tube(n, False)
            a = routing(k, b, 0.0, 64)
            for sector in (0, 16, 32, 48):
                rates = a.weights(np.eye(64)[sector])
                xyz = (
                    b.lower
                    + (a.index[:, :3] - 0.5 + 0.5 * np.eye(3)[a.index[:, 3]]) * b.pitch
                )
                v = rates @ xyz
                angle = np.pi * sector / 32
                self.assertGreater(v[0] * np.cos(angle) + v[1] * np.sin(angle), 0.65)
                self.assertLess(
                    abs(v[0] * np.sin(angle) - v[1] * np.cos(angle)), 1.0e-10
                )
            self.assertRaises(ValueError, a.weights, np.ones(63))
            self.assertRaises(ValueError, a.weights, -np.ones(64))

    def test_a_sealed_box_cannot_receive_a_flux(self):
        from drillbench.studio.lip_ports import routing
        from drillbench.studio.current import STOCK

        k, b = self.tube(3, False)
        k[:] = STOCK
        self.assertRaises(ValueError, routing, k, b, 0.0, 64)

    def test_occupancy_follows_tissue_and_respects_bone(self):
        from drillbench.studio.lip_ports import Bed
        from drillbench.studio.current import Chamber
        from drillbench.studio.surface_modes import TissueSurface
        from drillbench.studio.window import Access

        s = TissueSurface("dura")
        b = Chamber()
        x, y, z = b.xyz
        bone = (
            (x * x + (np.maximum(0.0, np.abs(y) - 1.7)) ** 2 > 2.0**2)
            & (np.abs(z + 3) < 3.0)
            & (np.abs(x) < 7.0)
            & (np.abs(y) < 7.0)
        )
        bed = Bed(Access(b, bone, {}), s)
        q = bed.mask(np.zeros_like(s.axis))
        self.assertTrue(q[bone].all())
        moved = bed.mask(-0.25 * s.axis)
        self.assertGreater(moved.sum(), q.sum())
        self.assertFalse(moved[[0, -1]].any())
        self.assertFalse(moved[:, :, [0, -1]].any())
        self.assertRaises(ValueError, bed.mask, np.full_like(s.axis, np.inf))
        for g in (0.05, 0.15, 0.35):
            y = s.axis * (-0.01)
            o, w = s.loading(y, g)
            gates = s.sectors(y, g)
            self.assertAlmostEqual(gates.mean(), o, places=12)
            self.assertTrue(np.all((gates >= 0.0) & (gates <= 1.0)))
