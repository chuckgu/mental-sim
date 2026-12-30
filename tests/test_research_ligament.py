"""Mechanical and pressure controls, before introducing thermal coupling."""

from unittest import TestCase
import numpy as np

from drillbench.studio.ligament import Insert, Contact, SITE_Z, HEAD, SCALE
from drillbench.studio.hydraulics import Supply, Circuit


def traverse(open_vessels=True, *, dt=0.002):
    state = Insert()
    for y in np.linspace(-1.65, 1.65, round(0.55 / dt)):
        state.step(
            Contact((0.0, float(y), SITE_Z), "blade" if open_vessels else "sham"), dt
        )
    return state


class Branches(TestCase):
    def test_matched_inactive_blade_and_opening(self):
        a, b = traverse(False), traverse()
        self.assertEqual(len(a.tissue.p.maps), 4)
        self.assertGreater(a.tissue.p.maps[0].sum(), 0)
        self.assertGreater(a.tissue.p.maps[1].sum(), 0)
        self.assertEqual(a.tissue.p.maps[3].sum(), 0)
        self.assertEqual(a.released_paths, 0)
        self.assertEqual(a.outlets().flows(0.0), (0.0, 0.0))
        self.assertEqual(b.released_paths, 2)
        self.assertGreater(b.tissue.opening().max(), a.tissue.opening().max())
        self.assertEqual(b.tissue.temp.max(), 0.0)
        self.assertAlmostEqual(b.tissue.circuit.issued, 0.0)
        self.assertEqual(b.tissue.circuit.mass, 0.0)
        self.assertEqual(b.tissue.circuit.drained, 0.0)
        self.assertLess(b.tissue.circuit.balance, 1e-12)
        self.assertGreater(b.conductance.min(), 0.0)
        self.assertEqual(len(b.sites), 2)
        np.testing.assert_allclose(b.sites[:, 1], [-1.38, 1.38], atol=0.15)
        self.assertAlmostEqual(b.conductance.sum(), b.tissue.circuit.rate * SCALE)
        self.assertEqual(b.outlets().flows(HEAD), (0.0, 0.0))
        self.assertEqual(b.outlets().flows(HEAD + 5), (0.0, 0.0))
        pressure = Circuit().steady(Supply(), b.outlets())
        self.assertGreater(pressure.blood, 0.0)
        self.assertAlmostEqual(
            pressure.blood, b.conductance.sum() * (HEAD - pressure.pressure_mmhg)
        )

    def test_dry_graph_and_chamber_connection_do_not_double_count(self):
        a = traverse()
        rates = a.conductance.copy()
        for _ in range(100):
            a.step(Contact((0.0, -1.38, SITE_Z + 0.7), "probe"), 0.002)
        self.assertEqual(a.tissue.circuit.issued, 0.0)
        self.assertEqual(a.tissue.net_heat, 0.0)
        self.assertEqual(a.tissue.dose.max(), 0.0)
        np.testing.assert_allclose(a.conductance, rates)
        self.assertEqual(a.released_paths, 2)
        self.assertAlmostEqual(a.outlets().flows(0)[0], HEAD * rates[0])

    def test_only_a_source_connected_branch_supplies_the_bath(self):
        a = Insert()
        for y in np.linspace(-1.65, 0, 100):
            a.step(Contact((0.0, float(y), SITE_Z), "blade"), 0.002)
        self.assertEqual(a.released_paths, 1)
        self.assertEqual(np.count_nonzero(a.conductance), 1)
        self.assertGreater(a.conductance[0], 0.0)
        self.assertEqual(a.outlets().flows(1.0)[1], 0.0)
        self.assertLess(a.tissue.circuit.balance, 1.0e-12)

    def test_unavailable_controls_and_bad_positions_are_rejected(self):
        for p, m in [
            ((0, 0), "blade"),
            ((0, 0, float("nan")), "probe"),
            ((0, 0, 0), "cut"),
        ]:
            with self.assertRaises(ValueError):
                Contact(p, m)
        with self.assertRaises(ValueError):
            Insert().step(Contact((0, 0, 0), "probe"), 0.01)

    def test_temporary_obstruction_recomputes_the_other_arm_and_reopens(self):
        a = traverse()
        before = a.conductance.copy()
        a.expose((False, True))
        self.assertEqual(a.conductance[0], 0.0)
        self.assertGreater(a.conductance[1], before[1])
        a.expose((False, False))
        self.assertEqual(a.outlets().flows(0.0), (0.0, 0.0))
        a.expose((True, True))
        np.testing.assert_array_equal(a.conductance, before)
        self.assertLess(a.tissue.circuit.balance, 1.0e-12)
        self.assertEqual(a.released_paths, 2)
