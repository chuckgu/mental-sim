"""Geometry, units, phase weights and the two actual vascular openings."""

from unittest import TestCase
import numpy as np
from drillbench.studio.coagulation import Vessels
from drillbench.studio.current import Chamber
from drillbench.studio.window import outline, tool_mask
from drillbench.studio.ligament import SITE_Z, Contact
from drillbench.studio.thermal_fixture import Fixture, support
from drillbench.studio.thermometry import Electrode, Tissue as T


def opened():
    v = Vessels()
    for y in np.linspace(-1.65, 1.65, 275):
        v.step(Contact((0.0, float(y), SITE_Z), "blade"), 0.002)
    return v


PROBE = Contact((0.0, -1.38, -5.88), "probe")


def fixture(n=3, gap=1.0):
    v = opened()
    b = Chamber(1 / n)
    x, y, z = b.xyz
    access = (
        (np.abs(x) > 2.0) & (np.abs(x) < 5.0) & (np.abs(y) < 4.0) & (z < 0) & (z > -6.0)
    )
    return Fixture.make(b, access, outline(b, v), v.sites, gap)


class ThermalGrid(TestCase):
    def test_support_has_the_same_outer_boundary_for_hidden_clearances(self):
        for n in (3, 6):
            cold = None
            for gap in (2 / 3, 4 / 3, 2.0):
                g = fixture(n, gap)
                b = g.box
                self.assertGreater(g.pad, 0)
                self.assertAlmostEqual(g.gap_mm, gap)
                self.assertLessEqual(abs(g.grid_gap_mm - gap), b.pitch / 2 + 1e-10)
                a = g.labels
                for kind in (
                    T.LIGAMENT,
                    T.CORTICAL,
                    T.CANCELLOUS,
                    T.FAT,
                    T.NERVE,
                    T.DURA,
                    T.WATER,
                    T.VESSEL,
                ):
                    self.assertGreater((a == kind).sum(), 0)
                self.assertTrue(
                    np.all((a[:, :, g.pad :] != 0) == (g.stock | g.sheet | support(b)))
                )
                self.assertFalse(np.any(a[:, :, g.pad :] == T.WATER))
                self.assertFalse(np.any((a[:, :, g.pad :] != 0) & tool_mask(b, PROBE)))
                wet = a[:, :, g.pad :] == 0
                if cold is not None:
                    np.testing.assert_array_equal(cold, wet)
                cold = wet

    def test_ligament_ends_are_sampled_at_covered_and_uncovered_positions(self):
        for n in (3, 6):
            g = fixture(n)
            cell = g.ring.indices[g.ring.weights > 0]
            self.assertTrue(
                np.all(g.labels[cell[:, 0], cell[:, 1], cell[:, 2] + g.pad] == T.VESSEL)
            )
            wet = (g.labels[:, :, g.pad :] == 0) & ~tool_mask(g.box, PROBE)
            tip = Electrode(radius_mm=PROBE.radius_mm)
            a = g.load(PROBE, tip, wet)
            self.assertAlmostEqual(a.tissue.sum(), 1.0)
            self.assertAlmostEqual(a.liquid.sum(), 1.0)
            self.assertGreater(a.cover.sum(), 1.0)
            self.assertTrue(np.all((a.cover >= 0) & (a.cover <= 1)))
            self.assertEqual(a.liquid[~wet].sum(), 0.0)
            self.assertEqual(a.tissue[g.labels == 0].sum(), 0.0)
            self.assertEqual(a.tissue[g.labels == T.WATER].sum(), 0.0)
            self.assertGreater(a.tissue[g.labels == T.VESSEL].sum(), 0.0)
            self.assertGreater(a.tissue[g.labels == T.NERVE].sum(), 0.0)
            self.assertAlmostEqual(a.tissue[g.labels == T.CORTICAL].sum(), 0.0)
            other = g.load(Contact((0.0, 1.38, -5.88), "probe"), tip, wet)
            self.assertGreater(other.tissue[g.labels == T.VESSEL].sum(), 0.0)
            self.assertLess(
                other.tissue[g.labels == T.NERVE].sum(),
                a.tissue[g.labels == T.NERVE].sum(),
            )

    def test_reject_missing_contact_and_unsupported_tissue(self):
        g = fixture()
        e = Electrode(radius_mm=0.88)
        wet = g.labels[:, :, g.pad :] == 0
        self.assertRaises(
            ValueError, g.load, Contact((0.0, -1.0, 0.0), "probe"), e, wet
        )
        self.assertRaises(
            ValueError, g.load, Contact((0.0, -1.0, -6.7), "blade"), e, wet
        )
        self.assertRaises(ValueError, g.load, PROBE, e, wet & False)
        self.assertRaises(ValueError, g.load, PROBE, Electrode(), wet)
        for gap in (0.01, 4.0, float("nan")):
            self.assertRaises(ValueError, fixture, gap=gap)
