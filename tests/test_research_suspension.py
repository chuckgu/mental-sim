"""Bulk concentration and hindered slip."""

import unittest

import numpy as np

from drillbench.studio.current import Boundary, Fluid
from drillbench.studio.particles import Particles
from drillbench.studio.capacity import Packing
from drillbench.studio.cloud import Source


class HinderedSettling(unittest.TestCase):
    def test_uniform_column_uses_the_production_drag(self):
        from scripts.research.column import column

        for phi in (0.05, 0.2, 0.4):
            for d in (0.015, 0.055, 0.125, 0.42):
                with self.subTest(phi=phi, d=d):
                    r = column(phi, d)
                    self.assertLess(r["worst_relative"], 0.05)
                    if d == 0.42 and phi == 0.4:
                        self.assertGreater(r["multiplier_relative"], 0.5)

    def test_marrow_does_not_add_solid_volume(self):
        water = Fluid()
        water.update(None, Boundary(irrigation=0.0, tip=(0.0, 0.0, 17.0)))
        h = water.box.pitch
        p = Particles(
            water,
            Source(
                np.zeros(2),
                np.zeros((2, 3)),
                np.zeros((2, 3)),
                np.full(2, 0.055),
                np.array([2000.0, 980.0]),
                np.full(2, 0.2 * h**3),
                np.array([0, 1]),
            ),
        )
        p.end = 2
        p.status.zero_()
        packing = Packing(p, exponent=4.48)
        packing.enforce(water.kind)
        self.assertAlmostEqual(
            float(p.hindrance.numpy().max()), (0.8) ** -4.48, places=5
        )
        self.assertEqual(float(p.hindrance.numpy().min()), 1.0)
