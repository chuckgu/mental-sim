"""Local exclusion and connectivity, independent of global mass conservation."""

import unittest

import numpy as np
from scipy.ndimage import label

from drillbench.studio.current import Chamber, Boundary, Fluid, FREE
from drillbench.studio.cloud import Source, SUSPENDED
from drillbench.studio.particles import Particles
from drillbench.studio.capacity import Packing, subdivide, Inlet, POCKET


class CapacityTests(unittest.TestCase):
    def test_entrance_connected_even_when_corridor_turns(self):
        f = Fluid(Chamber())
        b = f.box
        x, y, z = b.xyz
        core = (np.abs(x) < 2.0) & (np.abs(y) < 2.0) & (np.abs(z + 3.0) < 2.0)
        cavity = (np.abs(x) < 1.0) & (np.abs(y) < 1.0) & (np.abs(z + 3.0) < 1.0)
        tunnel = (x < 0.0) & (abs(y) < 0.2) & (abs(z + 3.0) < 0.2)
        reach = Inlet(f)
        for solid in (core & ~cavity, core & ~(cavity | tunnel)):
            f.update(solid, Boundary(irrigation=0.0), reset=True)
            reach.refresh()
            k = f.kind.numpy()
            components, n = label(k == FREE)
            truth = (k == FREE) & (components != components[1, 1, 1])
            np.testing.assert_array_equal(reach.kind.numpy() == POCKET, truth)
            self.assertEqual(n > 1, bool(np.any(solid & tunnel)))

    def test_overfull_blob_uses_open_faces_only(self):
        f = Fluid(Chamber())
        b = f.box
        wall = np.broadcast_to(abs(b.xyz[0]) < 0.10, b.shape)
        f.update(wall, Boundary(irrigation=0.0), reset=True)
        n = 91
        src = Source(
            np.zeros(n),
            np.tile([-1 / 3, 2.0, -3.0], (n, 1)),
            np.zeros((n, 3)),
            np.full(n, 0.055),
            np.full(n, 2000.0),
            np.full(n, 0.016),
            np.zeros(n, dtype=int),
        )
        src = subdivide(src, b.pitch)
        self.assertAlmostEqual(src.volume_mm3.sum(), 91 * 0.016)
        previous = None
        for _ in range(2):
            p = Particles(f, src)
            p.status.zero_()
            p.end = src.time_s.size
            packing = Packing(p)
            packing.enforce(f.kind)
            packing.report()
            xyz = p.position.numpy().copy()
            self.assertTrue((xyz[:, 0] < 0.0).all())
            cell = (np.floor((xyz - b.lower) / b.pitch).astype(int) + 1).T
            fill = np.bincount(
                np.ravel_multi_index(cell, b.shape), weights=src.volume_mm3
            )
            self.assertLessEqual(fill.max(), b.pitch**3)
            self.assertEqual(int((p.status.numpy() == SUSPENDED).sum()), len(xyz))
            if previous is not None:
                np.testing.assert_array_equal(xyz, previous)
            previous = xyz

    def test_spill_leaves_a_one_cell_slot_along_the_shaft(self):
        f = Fluid()
        b = f.box
        x, y, z = b.xyz
        side = (x > 1.11) & (x < 2.25) & (abs(y) < 1.4) & (z < 1.0) & (z > -3.5)
        slit = (abs(x - 4 / 3) < 0.1) & (abs(y) < 0.1) & (z > -1.0)
        f.update(
            side & ~slit, Boundary(tip=(0.0, 0.0, -3.5), irrigation=0.0), reset=True
        )
        connected = Inlet(f)
        connected.refresh()
        src = Source(
            np.zeros(1),
            np.array([[4 / 3, 0.0, -5 / 6]]),
            np.zeros((1, 3)),
            np.array([0.055]),
            np.array([2000.0]),
            np.array([0.21]),
            np.zeros(1, int),
        )
        p = Particles(f, subdivide(src, b.pitch))
        p.end = len(p.source.time_s)
        p.status.zero_()
        packing = Packing(p)
        packing.enforce(connected.kind)
        self.assertGreaterEqual(packing.report()["max_hops"], 6)
        xyz = p.position.numpy()
        self.assertTrue((xyz[:, 2] >= -1.0).all())
        self.assertTrue((xyz[:, 2] > 1.0).any())
        down = xyz[:, 2] < 1.0
        self.assertTrue((abs(xyz[down, 0] - 4 / 3) < b.pitch * 0.5).all())
        self.assertTrue((abs(xyz[down, 1]) < b.pitch * 0.5).all())
        self.assertAlmostEqual(p.source.volume_mm3.sum(), 0.21)

    def test_powder_stays_in_a_space_that_the_burr_plugs(self):
        """A closed space below a plate is water. A gap round the burr is not."""
        f = Fluid()
        b = f.box
        x, y, z = b.xyz
        plate = (abs(z + 3.0) < 1.0) & (np.hypot(x, y) > 1.5)
        f.update(
            np.broadcast_to(plate, b.shape),
            Boundary(tip=(0.0, 0.0, -3.0), irrigation=0.0),
            reset=True,
        )
        below = np.broadcast_to(z < -4.0, b.shape)
        src = Source(
            np.zeros(1),
            np.array([[2.0, 0.0, -5.0]]),
            np.zeros((1, 3)),
            np.array([0.055]),
            np.array([2000.0]),
            np.array([1.0e-4]),
            np.zeros(1, int),
        )
        for known in (False, True):
            water = Inlet(f)
            if known:
                water.room.assign((below & (f.kind.numpy() == FREE)).astype(np.int32))
            water.refresh()
            inside = below & (f.kind.numpy() == FREE)
            # The wound bleeds only into water that reaches the inlet.
            self.assertEqual(set(water.kind.numpy()[inside]), {POCKET})
            space = water.space.numpy()
            self.assertEqual(set(space[inside]), {FREE if known else POCKET})
            above = np.broadcast_to(z > -2.0, b.shape)
            np.testing.assert_array_equal(space[above], water.kind.numpy()[above])
            p = Particles(f, src)
            p.end = 1
            p.status.zero_()
            packing = Packing(p)
            packing.enforce(water.space)
            if known:
                packing.report()
                np.testing.assert_allclose(p.position.numpy()[0], [2.0, 0.0, -5.0])
            else:
                with self.assertRaisesRegex(RuntimeError, "Inaccessible"):
                    packing.report()

    def test_both_phases_share_one_capacity_even_at_walls(self):
        f = Fluid(Chamber(1 / 6))
        f.update(
            np.broadcast_to(f.box.xyz[2] < 0.0, f.box.shape),
            Boundary(tip=(5.0, 0.0, 3.0), irrigation=0.0),
            reset=True,
        )
        h = f.box.pitch
        n = 120
        tags = np.arange(n) % 2
        x = np.tile([-1.0, 1.7, 0.00001], (n, 1))
        x[::3, 0] += h
        x[1::3, 1] += h
        v = np.tile([0.0, 0.0, -2.0], (n, 1))
        s = Source(
            np.zeros(n),
            x,
            v,
            np.full(n, 0.125),
            np.where(tags, 980.0, 2000.0),
            np.linspace(0.0002, 0.004, n),
            tags,
        )
        from drillbench.studio.cloud import account

        for limit in (0.5, 0.6, 0.64):
            p = Particles(f, subdivide(s, h))
            packing = Packing(p, limit)
            for i in range(1, 6):
                p.advance((i - 1) * 0.01, i * 0.01, 0.001)
                packing.enforce(f.kind)
                xyz = p.position.numpy()
                idx = (np.floor((xyz - f.box.lower) / h).astype(int) + 1).T
                keys = np.ravel_multi_index(idx, f.box.shape)
                volume = p.source.volume_mm3
                fill = np.bincount(keys, weights=volume) / h**3
                self.assertLessEqual(fill.max(), limit + 1e-10)
                self.assertTrue((xyz[:, 2] >= 0).all())
                balance = account(p.source.phase, p.status.numpy(), volume)
                for j, r in enumerate(balance):
                    self.assertAlmostEqual(r.released, s.volume_mm3[tags == j].sum())
                    self.assertLess(r.relative, 1e-12)
            self.assertGreater(packing.report()["corrections"], 0)
            self.assertLessEqual(packing.report()["max_fill"], limit)

    def test_stop_support_then_withdraw(self):
        from drillbench.studio.current import BURR
        from drillbench.studio.cloud import DEPOSITED

        f = Fluid()
        box = f.box
        empty = np.zeros(box.shape, bool)
        f.update(empty, Boundary(tip=(0.0, 0.0, 0.0), irrigation=0.0), reset=True)
        x, y, z = (a.ravel() for a in box.xyz)
        i = np.argmin(abs(x - 4 / 3))
        j = np.argmin(abs(y))
        k = np.flatnonzero(f.kind.numpy()[i, j] == BURR)[-1] + 1
        pos = np.array([[x[i], y[j], z[k] - 0.5 * box.pitch + 0.001]])
        src = Source(
            np.zeros(1),
            pos,
            np.zeros_like(pos),
            np.full(1, 0.125),
            np.full(1, 2000.0),
            np.full(1, 1e-4),
            np.zeros(1, int),
        )
        p = Particles(f, src)
        packing = Packing(p)
        p.advance(0.0, 0.01, 0.001)
        packing.enforce(f.kind)
        self.assertEqual(p.status.numpy()[0], DEPOSITED)
        f.update(empty, Boundary(tip=(0.0, 0.0, 4.0), irrigation=0.0), reset=True)
        p.advance(0.01, 0.02, 0.001)
        packing.enforce(f.kind)
        self.assertEqual(p.status.numpy()[0], SUSPENDED)
        self.assertLess(p.position.numpy()[0, 2], pos[0, 2] - 0.001)
        self.assertEqual(packing.report()["contact_mm3"], 0.0)

    def test_unreachable_excess_is_an_explicit_failure(self):
        f = Fluid()
        box = f.box
        x, y, z = box.xyz
        shell = (abs(x) < 1.5) & (abs(y) < 1.5) & (abs(z + 3.5) < 1.5)
        pocket = (abs(x) < 0.1) & (abs(y) < 0.1) & (abs(z + 3.5) < 0.1)
        f.update(shell & ~pocket, Boundary(irrigation=0.0), reset=True)
        src = Source(
            np.zeros(1),
            np.array([[0.0, 0.0, -3.5]]),
            np.zeros((1, 3)),
            np.full(1, 0.1),
            np.full(1, 2000.0),
            np.full(1, 0.035),
            np.zeros(1, int),
        )
        p = Particles(f, subdivide(src, box.pitch))
        p.status.zero_()
        p.end = len(p.source.time_s)
        packing = Packing(p)
        packing.enforce(f.kind)
        with self.assertRaisesRegex(RuntimeError, "Inaccessible"):
            packing.report()


class MechanicalOutletTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drillbench.studio.wet import record, Experiment

        cls.tape = record(Experiment(width=0.0), capture=False)

    def test_no_shortcut_at_the_base(self):
        from drillbench.studio.outlet import opening_ticks

        tape = self.tape
        gates = opening_ticks(tape)
        for tick in [0, *range(1, len(tape.ends), 43), len(tape.ends)]:
            np.testing.assert_array_equal(gates > tick, tape.solid(tick, fluid=True))

    def test_identical_points_in_open_space_on_three_meshes(self):
        from drillbench.studio.outlet import opening_ticks, outlets
        from drillbench.studio.cloud import release
        from drillbench.studio.lamina import TOP, RADIUS
        from drillbench.studio.current import SHAFT

        t = self.tape
        g = t.trial.world.grid
        raw = release(t.trial)
        moved = outlets(t, raw)
        tick = np.searchsorted(t.trial.samples["time_s"], raw.time_s)
        tip = t.trial.samples["tip_mm"][tick] - TOP
        prior = None
        for n in (3, 6, 9):
            box = Chamber(1 / n)
            coord = moved.position_mm
            centres = box.lower + box.pitch * (
                np.floor((coord - box.lower) / box.pitch) + 0.5
            )
            radius = centres - tip
            self.assertTrue(np.all(np.linalg.norm(radius, axis=1) >= RADIUS))
            self.assertFalse(
                np.any(
                    (np.linalg.norm(radius[:, :2], axis=1) < SHAFT) & (radius[:, 2] > 0)
                )
            )
            index = (
                np.floor((centres + TOP - g.lo) / g.h + 0.5)
                .astype(int)
                .clip(0, np.array(g.shape) - 1)
            )
            self.assertTrue(np.all(opening_ticks(t)[tuple(index.T)] <= tick + 1))
            sp = subdivide(moved, box.pitch)
            if prior is not None:
                np.testing.assert_array_equal(sp.position_mm, prior)
            prior = sp.position_mm
            self.assertAlmostEqual(sp.volume_mm3.sum(), raw.volume_mm3.sum())
        for name in (
            "time_s",
            "velocity_mm_s",
            "phase",
            "volume_mm3",
            "diameter_mm",
            "density",
        ):
            np.testing.assert_array_equal(getattr(moved, name), getattr(raw, name))
