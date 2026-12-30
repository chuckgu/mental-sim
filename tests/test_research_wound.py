"""Blood boundaries come from removed cancellous stock, never outer surfaces."""

from dataclasses import replace
import unittest
import numpy as np

from drillbench.studio.current import Boundary, Chamber
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.hydraulics import Supply
from drillbench.studio.wound import Lesion, Wound

POSE = Boundary(tip=(0, 0, 13), irrigation=0)


def fixture(n=3, lesion=Lesion()):
    f = PressureFlow(Chamber(1 / n))
    x, y, z = f.box.xyz
    block = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
    tissue = block & (z < -1.8) & (z > -4.2)
    w = Wound(f, block, tissue, lesion)

    def notch(right, bottom=-4.0, *, pose=POSE):
        cut = block & ~((x < right) & (x > -0.5) & (abs(y) < 1) & (z > bottom))
        f.geometry(cut, pose, sources=w)

    return f, w, block, notch


class Exposure(unittest.TestCase):
    def test_intact_and_cortical_stock_are_dry(self):
        f, w, block, notch = fixture()
        f.geometry(block, POSE, sources=w)
        self.assertEqual(w.area_mm2, 0)
        self.assertEqual(w.model.flows(0), (0, 0))
        notch(2, -1)
        self.assertEqual(w.area_mm2, 0)
        self.assertFalse(w.lumen)
        self.assertEqual(f.drive(Supply(), w.model).blood, 0)

    def test_cut_creates_connected_diffuse_wall_and_one_lumen_on_both_grids(self):
        for n in (3, 6):
            with self.subTest(n=n):
                f, w, _, notch = fixture(n)
                notch(1.0)
                self.assertGreater(w.area_mm2, 0)
                self.assertFalse(w.lumen)
                notch(1.5)
                self.assertTrue(w.lumen)
                self.assertAlmostEqual(w.lumen_mm2, 1 / 9)
                self.assertAlmostEqual(w.model.vein_conductance, 0.1)
                r = f.drive(Supply(), w.model)
                self.assertAlmostEqual(
                    r.wall, (28 - r.pressure_mmhg) * 1e-4 * w.area_mm2
                )
                self.assertAlmostEqual(r.vein, (28 - r.pressure_mmhg) / 10)
                m = f.check()
                self.assertLess(m.relative, 1e-6)
                self.assertEqual(m.wall_leak, 0)
                self.assertAlmostEqual(m.wall, r.wall, delta=1e-8)
                self.assertAlmostEqual(m.vein, r.vein, delta=1e-7)
                self.assertGreater(r.vein, r.wall)
                self.assertEqual(w.model.flows(28), (0, 0))
                self.assertEqual(w.model.flows(40), (0, 0))

    def test_isolated_pocket_and_tool_coverage_cannot_inject(self):
        f, w, block, notch = fixture()
        x, y, z = f.box.xyz
        hole = (x < 1.5) & (x > -0.5) & (abs(y) < 1) & (z > -4) & (z < -2)
        f.geometry(block & ~hole, POSE, sources=w)
        self.assertEqual(w.area_mm2, 0)
        self.assertFalse(w.lumen)
        notch(1.5)
        self.assertTrue(w.lumen)
        notch(1.5, pose=replace(POSE, tip=(0.75, 0, -3.15)))
        self.assertFalse(w.lumen)
        self.assertEqual(f.drive(Supply(), w.model).vein, 0)

    def test_lesion_conductance_and_null_controls(self):
        for k in (3.0e-5, 1.0e-4, 3.0e-4, 0.0):
            f, w, _, notch = fixture(lesion=Lesion(49.1, k=k, vein=False))
            notch(1.5)
            self.assertFalse(w.lumen)
            self.assertAlmostEqual(w.model.flows(0)[0], k * 49.1 * w.area_mm2)
            self.assertEqual(w.model.flows(0)[1], 0)
        for opts in (dict(k=-1), dict(resistance=0), dict(pressure_mmhg=np.nan)):
            with self.assertRaises(ValueError):
                Lesion(**opts)
