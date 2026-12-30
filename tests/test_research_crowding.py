"""Bulk concentration, lagged slip and local correction accounting."""

import unittest

import numpy as np

from drillbench.studio.current import Boundary, Chamber, Fluid
from drillbench.studio.cloud import Source
from drillbench.studio.particles import Particles, SUSPENDED
from drillbench.studio.capacity import Packing


def material(x, d, v, phases=None):
    n = len(x)
    phase = np.zeros(n, np.int32) if phases is None else phases
    return Source(
        np.zeros(n),
        np.asarray(x),
        np.zeros((n, 3)),
        np.broadcast_to(d, (n,)),
        np.where(phase == 0, 2000.0, 980.0),
        np.broadcast_to(v, (n,)),
        phase,
    )


class CorrectionAccounting(unittest.TestCase):
    def test_one_young_clump_and_one_old_clump(self):
        water = Fluid(Chamber())
        water.update(None, Boundary(irrigation=0.0, tip=(0.0, 0.0, 17.0)))
        for age in (0, 1000, 2000):
            p = Particles(water, material(np.zeros((8, 3)), 0.015, 0.01))
            p.end = 8
            p.status.zero_()
            p.time_us = age
            packing = Packing(p)
            packing.enforce(water.kind)
            count = packing.history()
            self.assertGreater(count["max_moves"], 0)
            self.assertEqual(count["max_moves"], 1)
            self.assertAlmostEqual(count["total_mm3"], 0.06)
            self.assertAlmostEqual(count["first_ms_mm3"], 0.06 if age <= 1000 else 0.0)
            self.assertAlmostEqual(count["release_mm3"], 0.06 if not age else 0.0)
            self.assertEqual(count["first_ms_mm3"], count["young_overload_mm3"])
            self.assertAlmostEqual(count["half_share"], 3 / 8)
            self.assertTrue((p.status.numpy() == SUSPENDED).all())
            self.assertEqual(packing.report()["corrections"], 6)

    def test_old_neighbours_can_displace_a_small_fresh_release(self):
        water = Fluid()
        water.update(None, Boundary(irrigation=0.0, tip=(0.0, 0.0, 17.0)))
        s = material(np.zeros((3, 3)), 0.015, 0.01)
        s.time_s[-1] = 0.002
        p = Particles(water, s)
        p.end = 3
        p.status.zero_()
        p.time_us = 2000
        packing = Packing(p)
        packing.enforce(water.kind)
        x = packing.history()
        self.assertAlmostEqual(x["first_ms_mm3"], 0.01)
        self.assertEqual(x["young_overload_mm3"], 0.0)
        self.assertAlmostEqual(x["total_mm3"], packing.report()["displaced_mm3"])
