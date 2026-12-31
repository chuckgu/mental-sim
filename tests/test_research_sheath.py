"""Saline from around the lens keeps its flow, speed and direction."""

import math
import unittest

import numpy as np

from drillbench.studio.blood import Blood
from drillbench.studio.capacity import Inlet
from drillbench.studio.current import Boundary, Chamber, FREE, POCKET
from drillbench.studio.perfusion import ChamberRun, Control
from drillbench.studio.pressure_flow import (
    PressureFlow,
    carrier_interval,
    controlled,
)
from drillbench.studio.sheath import Jet, JetFlow, from_lens
from drillbench.studio.wet import Experiment, irrigate
from drillbench.studio.wound import Lesion

EMPTY = Boundary(tip=(0.0, 0.0, 17.0), irrigation=0.0)


def axis(f, distances):
    """Grid coordinates of points on the axis of the jet."""
    p = np.array([*f.jet.centre_mm, -f.box.lower[2]])
    p = p + np.outer(distances, f.jet.aim)
    return (p - f.box.lower) / f.box.pitch + 0.5


def along(f, distances):
    """Velocity on the axis of the jet, between cell centres."""
    q = axis(f, distances)
    i = np.floor(q).astype(int)
    t = q - i
    v = f.velocity.numpy()
    out = np.zeros((len(q), 3))
    for corner in np.ndindex(2, 2, 2):
        w = np.prod(np.where(corner, t, 1.0 - t), axis=1)
        out += w[:, None] * v[tuple((i + corner).T)]
    return out


class Geometry(unittest.TestCase):
    def test_open_area_of_the_ring_on_the_line_of_sight(self):
        j = from_lens(lens_mm=4.0, sheath_mm=5.3)
        ring = 0.25 * math.pi * (5.3**2 - 4.0**2)
        self.assertAlmostEqual(math.pi * j.radius_mm**2, ring)
        # The axis must pass the middle of the block's top, as the camera does.
        t = 8.0 / -j.aim[2]
        x, y = (c + t * a for c, a in zip(j.centre_mm, j.aim))
        self.assertLess(math.hypot(x, y), 0.5)
        self.assertGreater(from_lens(sheath_mm=6.0).radius_mm, j.radius_mm)

    def test_rejects_what_cannot_enter_through_the_roof(self):
        good = dict(centre_mm=(0.0, 0.0), aim=(0.0, 0.0, -1.0), radius_mm=1.7)
        Jet(**good)
        for bad in (
            dict(centre_mm=(7.0, 0.0)),
            dict(aim=(0.0, 0.0, 1.0)),
            dict(aim=(0.8, 0.0, -0.6001)),
            dict(aim=(math.sqrt(0.84), 0.0, -0.4)),
            dict(radius_mm=0.3),
            dict(aim=(0.6, 0.0, -0.8), centre_mm=(6.2, 0.0)),
        ):
            with self.subTest(**bad), self.assertRaises(ValueError):
                Jet(**dict(good, **bad))
        with self.assertRaises(ValueError):
            from_lens(lens_mm=5.3, sheath_mm=5.3)


class Water(unittest.TestCase):
    def test_jet_keeps_its_speed_and_direction_on_both_grids(self):
        s = np.array([0.5, 1.0, 2.0, 4.0, 6.0, 8.0])
        for n, rpm in ((3, 0.0), (3, 80000.0), (6, 0.0)):
            with self.subTest(cells_per_mm=n, rpm=rpm):
                f = JetFlow(Chamber(1 / n))
                tip = (3.0, 3.0, -4.0) if rpm else EMPTY.tip
                f.geometry(None, Boundary(tip=tip, rpm=rpm, irrigation=0.0))
                dt = carrier_interval(f.box)
                # The front of the jet needs 0.14 s to pass 8 mm and settle.
                for _ in range(round(0.15 / dt)):
                    f.advance(controlled(170.0, dt))
                area = int(f.areas[1]) * f.box.pitch**2
                aim = np.array(f.jet.aim)
                ideal = math.pi * f.jet.radius_mm**2 / -aim[2]
                self.assertLess(abs(area / ideal - 1.0), 0.03)
                v = along(f, s) / (170.0 / 0.06 / area / -aim[2])
                np.testing.assert_allclose(v @ aim, 1.0, atol=0.05)
                self.assertLess(np.abs(v - np.outer(v @ aim, aim)).max(), 0.05)
                self.assertLess(f.flux_error, 1.0e-6)
                self.assertEqual(f.leak(), 0.0)
                # The hole in the side wall of the older chamber stays shut.
                self.assertEqual(np.abs(f.face.numpy()[0]).max(), 0.0)

    def test_a_space_behind_one_open_face_finds_its_pressure(self):
        """As below the lamina while the burr plugs the first opening."""
        box = Chamber()
        x, y, z = box.xyz
        room = (abs(x) < 4.0) & (abs(y) < 4.0) & (z < -5.0) & (z > -6.6)
        hole = (abs(x) < 0.1) & (abs(y) < 0.1) & (z < 0.0) & (z > -5.0)
        stock = np.broadcast_to(z < 0.0, box.shape) & ~room & ~hole
        i, j = (int(np.argmin(abs(a))) for a in (x, y))
        k = int(np.flatnonzero(z.ravel() < -5.0)[-1])
        for flow in (JetFlow, PressureFlow):
            f = flow(box)
            f.geometry(stock, EMPTY)
            for _ in range(3):
                f.advance(controlled(170.0, 0.001))
            # A push into the closed space. Only its pressure can stop it.
            star = f.star.numpy()
            star[i, j, k, 2] = -6000.0
            f.star.assign(star)
            if flow is PressureFlow:  # sweeps alone, as the older results used them
                with self.assertRaisesRegex(FloatingPointError, "Unresolved"):
                    f._project_step()
                continue
            for turn in (1, 2):  # captured, then launched again
                f.phi.zero_()
                f._project_step()
                self.assertEqual(f.finished, turn)
                self.assertLess(f.peak, 1.0)
                self.assertLess(abs(f.face.numpy()[i, j, k, 2]), 0.5)
                self.assertEqual(f.leak(), 0.0)

    def test_a_pressure_far_from_zero_is_levelled(self):
        """After minutes the level hides the differences from 32 bits."""
        f = JetFlow(Chamber())
        f.geometry(None, EMPTY)
        for _ in range(20):
            f.advance(controlled(170.0, 0.001))
        self.assertEqual(f.finished, 0)
        phi, face = f.phi.numpy(), f.face.numpy()
        free = f.kind.numpy() == FREE
        f.phi.assign(np.where(free, phi + 1.0e6, phi).astype(np.float32))
        f._project_step()
        self.assertTrue(f.levelled)
        self.assertEqual(f.finished, 2)
        self.assertLess(f.peak, 1.0)
        self.assertLess(np.abs(f.phi.numpy()[free]).max(), 1.0e4)
        self.assertLess(np.abs(f.face.numpy() - face).max(), 0.01 * np.abs(face).max())
        # A field that no pressure can balance still stops the task.
        f.star.assign(np.full_like(f.star.numpy(), np.nan))
        with self.assertRaises((FloatingPointError, RuntimeError)):
            f._project_step()

    def test_inlet_component_starts_at_the_roof(self):
        f = JetFlow(Chamber())
        _, _, z = f.box.xyz
        plate = np.broadcast_to((z > -4.0) & (z < -2.0), f.box.shape)
        f.geometry(plate, EMPTY)
        water = Inlet(f)
        water.refresh()
        free = f.kind.numpy() == FREE
        above = np.broadcast_to(z > -2.0, free.shape) & free
        below = np.broadcast_to(z < -4.0, free.shape) & free
        kind = water.kind.numpy()
        self.assertEqual(set(kind[above]), {FREE})
        self.assertEqual(set(kind[below]), {POCKET})

    def test_new_saline_is_clear_and_blood_is_only_washed_out(self):
        f = JetFlow(Chamber())
        f.geometry(None, EMPTY)
        f.advance(controlled(170.0, 0.001))
        b = Blood(f)
        b.seed(np.where(f.kind.numpy() == FREE, 0.25, 0.0))
        start = b.report().liquid_ml
        for _ in range(60):
            f.advance(controlled(170.0, 0.001))
            b.advance(0.001)
        r = b.report()
        self.assertLess(r.relative, 1.0e-9)
        self.assertLess(r.liquid_ml, start)
        cells = np.rint(axis(f, np.array([0.5, 1.0, 2.0, 4.0, 6.0]))).astype(int)
        self.assertLess(b.concentration.numpy()[tuple(cells.T)].max(), 0.01)
        self.assertAlmostEqual(b.concentration.numpy()[8, 40, 20], 0.25, places=3)


class Coupling(unittest.TestCase):
    def test_cut_powder_tube_and_pressure_run_on_the_jet(self):
        tape = irrigate(Experiment(width=0), capture=False)
        reports = {}
        for name, jet in (("side", None), ("lens", from_lens())):
            b = ChamberRun(tape, lesion=Lesion(8.3), jet=jet)
            b.advance(0.3, Control(mouth_mm=(3.0, 0.0, 0.8)))
            reports[name] = r = b.report()
            self.assertLess(r["max_material_relative"], 1.0e-6)
            self.assertLess(r["max_flow_relative"], 1.0e-6)
            self.assertIsNone(r["failure"])
        a, b = reports["side"], reports["lens"]
        self.assertEqual(a["engine"], "atlas-l4-perfusion/1")
        self.assertEqual(b["engine"], "atlas-l4-perfusion/3")
        # Same cut and same circuit. Only the way of the water differs.
        for key in ("removed_mm3", "max_pressure_mmhg", "cut_clock_s"):
            self.assertEqual(a[key], b[key])
        self.assertNotEqual(a["mineral_mm3"], b["mineral_mm3"])


if __name__ == "__main__":
    unittest.main()
