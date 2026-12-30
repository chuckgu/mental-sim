"""Particle controls exercise the same kernels as the moving wet task."""

import unittest
import numpy as np
import warp as wp
from drillbench.studio.current import Chamber, Boundary, Fluid
from drillbench.studio.cloud import (
    Source,
    SUSPENDED,
    DEPOSITED,
    ASPIRATED,
    EXITED,
    account,
)
from drillbench.studio.particles import Particles, Roster
from drillbench.studio.saline import terminal_mm_s


def source(positions, sizes, velocities=None, rho=None):
    n = len(sizes)
    return Source(
        np.zeros(n),
        np.asarray(positions, float),
        np.zeros((n, 3)) if velocities is None else np.asarray(velocities, float),
        np.asarray(sizes),
        np.full(n, 2000.0) if rho is None else np.array(rho),
        np.arange(1, n + 1, dtype=float) / n,
        np.zeros(n, dtype=int),
    )


class ParticleControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Chamber()
        cls.water = Fluid(cls.box)
        cls.empty = np.zeros(cls.box.shape, bool)

    def test_kernel_reaches_terminal_slip(self):
        self.water.update(self.empty, Boundary(irrigation=0), reset=True)
        sizes = [0.015, 0.055, 0.125, 0.420, 0.100, 0.100]
        rho = [2000] * 4 + [980, 1030]
        x = np.repeat([[4.0, 1.0, 4.0]], len(sizes), axis=0)
        p = Particles(self.water, source(x, sizes, rho=rho))
        for t in range(0, 200, 10):
            p.advance(t * 0.001, (t + 10) * 0.001, 0.001)
        v = p.velocity.numpy()
        ref = [terminal_mm_s(d, r) for d, r in zip(sizes, rho)]
        np.testing.assert_allclose(-v[:, 2], ref, rtol=0.002)
        np.testing.assert_allclose(v[:, :2], 0.0)
        self.assertTrue((p.status.numpy() == SUSPENDED).all())

    def test_thin_wall_cannot_be_skipped_and_settled_mass_returns(self):
        x, y, z = self.box.xyz
        floor = np.broadcast_to((z < 0.0) & (z >= -0.34), self.box.shape)
        self.water.update(floor, Boundary(irrigation=0), reset=True)
        p = Particles(
            self.water, source([[4.0, 0.0, 0.72]], [0.42], [[0, 0, -13000.0]])
        )
        p.advance(0.0, 0.01, 0.001)
        self.assertEqual(p.status.numpy()[0], DEPOSITED)
        self.assertGreaterEqual(p.position.numpy()[0, 2], 0.0)
        self.water.update(self.empty, Boundary(irrigation=0), reset=True)
        p.advance(0.01, 0.02, 0.001)
        self.assertEqual(p.status.numpy()[0], SUSPENDED)
        self.assertLess(p.position.numpy()[0, 2], 0.0)

    def test_suction_and_portal_crossing(self):
        self.water.update(
            self.empty, Boundary(mouth=(4.0, 0.0, 1.0), suction=120.0), reset=True
        )
        p = Particles(
            self.water, source([[4.0, 0.0, 0.97], [8.0, 1.5, 4.0]], [0.015, 0.015])
        )
        p.advance(0.0, 0.01, 0.001)
        np.testing.assert_array_equal(p.status.numpy(), [ASPIRATED, EXITED])
        before = p.position.numpy().copy()
        p.advance(0.01, 0.02, 0.001)
        np.testing.assert_array_equal(before, p.position.numpy())

    def test_shear_lifts_deposit(self):
        floor = np.broadcast_to(self.box.xyz[2] < 0.0, self.box.shape)
        self.water.update(floor, Boundary(irrigation=0), reset=True)
        p = Particles(self.water, source([[4.0, 0.0, 0.004]], [0.125]))
        p.advance(0.0, 0.01, 0.001)
        self.assertEqual(p.status.numpy()[0], DEPOSITED)
        self.water.update(
            floor, Boundary(mouth=(4.0, 0.0, 0.5), suction=120.0), reset=True
        )
        p.advance(0.01, 0.02, 0.001)
        self.assertNotEqual(p.status.numpy()[0], DEPOSITED)

    def test_ledger_by_colour(self):
        phase = np.tile([0, 1], 4)
        state = np.repeat([0, 1, 2, 3], 2)
        v = np.arange(1.0, 9.0)
        a, b = account(phase, state, v)
        self.assertEqual(a.released, 16.0)
        self.assertEqual(b.released, 20.0)
        self.assertEqual(a.aspirated, 5.0)
        self.assertEqual(b.deposited, 4.0)
        self.assertEqual(a.relative, 0.0)
        with self.assertRaises(ValueError):
            account(phase, state - 1, v)


class RosterControls(unittest.TestCase):
    def test_finished_packets_are_dropped_and_the_others_keep_their_order(self):
        status = wp.array(np.full(10, SUSPENDED), dtype=int)
        roster = Roster(status)

        def listed():
            return roster.ids.numpy()[: roster.count].tolist()

        roster.sync(4)
        roster.sync(7)
        self.assertEqual(listed(), list(range(7)))
        after = np.full(10, SUSPENDED)
        after[[1, 6]], after[3], after[4] = EXITED, ASPIRATED, DEPOSITED
        status.assign(after)
        for _ in range(Roster.EVERY - 1):
            roster.drop_finished()
        self.assertEqual(roster.count, 7)
        roster.drop_finished()
        self.assertEqual(listed(), [0, 2, 4, 5])
        roster.sync(9)
        self.assertEqual(listed(), [0, 2, 4, 5, 7, 8])
        # A new run on the same buffers starts over.
        roster.sync(3)
        self.assertEqual(listed(), [0, 1, 2])
