"""A covered opening and a permanently changed outlet are distinguishable."""

from unittest import TestCase
import math
import numpy as np
from drillbench.engine import wp
from drillbench.studio.current import Chamber
from drillbench.studio.window import outline
from drillbench.studio.ligament import Contact, SITE_Z, HEAD, Insert, SCALE, OpenEnds
from drillbench.studio.coagulation import Vessels, Ring, Readout


def cross(opened=True, cls=Vessels):
    v = cls()
    for y in np.linspace(-1.65, 1.65, 275):
        v.step(Contact((0.0, float(y), SITE_Z), "blade" if opened else "sham"), 0.002)
    return v


class Network(TestCase):
    def test_port_obstruction_and_irreversible_survival_are_independent(self):
        v = cross()
        base = cross(cls=Insert)
        for gate in ((True, True), (False, True), (False, False), (True, True)):
            base.expose(gate)
            v.expose(gate)
            np.testing.assert_array_equal(v.conductance, base.conductance)
        latent = HEAD * v.conductance
        self.assertTrue((latent > 0).all())
        self.assertEqual(v.outlets().flows(HEAD), (0.0, 0.0))
        v.expose((False, False))
        np.testing.assert_array_equal(v.unloaded(), latent)
        np.testing.assert_array_equal(v.conductance, np.zeros(2))
        v.attenuate((0.75, 0.75))
        self.assertTrue((v.unloaded() < latent).all())
        v.attenuate((0.125, 0.75))
        c = OpenEnds(v.tissue.p)
        c.gap[:] = v.tissue.circuit.gap
        c.seal[v.feed] = [0.875, 0.25]
        c.solve()
        expected = HEAD * (SCALE * c.out[v.feed])
        np.testing.assert_allclose(v.unloaded(), expected, atol=1e-14)
        self.assertEqual(v.outlets().flows(0), (0.0, 0.0))
        v.expose((True, True))
        np.testing.assert_allclose(v.outlets().flows(0), expected, atol=1e-14)
        # A shared upstream resistance redirects some flow to the less
        # obstructed outlet even though its patency is below baseline.
        self.assertLess(v.unloaded().sum(), latent.sum())
        self.assertLess(v.unloaded()[0], latent[0])
        self.assertGreater(v.unloaded()[1], latent[1])
        self.assertLess(c.balance, 1e-12)
        v.attenuate((0.0, 0.0))
        self.assertEqual(v.unloaded().sum(), 0.0)
        self.assertEqual(v.released_paths, 2)

    def test_no_incision_no_blood_and_no_virtual_heat(self):
        v = cross(False)
        self.assertEqual(v.released_paths, 0)
        for share in ((1.0, 1.0), (0.1, 0.01), (0.0, 0.0)):
            v.attenuate(share)
            np.testing.assert_array_equal(v.unloaded(), np.zeros(2))
        self.assertEqual(v.tissue.net_heat, 0.0)
        self.assertEqual(v.tissue.circuit.issued, 0.0)
        self.assertEqual(v.tissue.dose.max(), 0.0)

    def test_no_implicit_reopening(self):
        v = cross()
        v.attenuate((0.5, 0.5))
        for values in ((0.6, 0.5), (0.5,), (-0.1, 0.0), (0.5, math.nan)):
            self.assertRaises(ValueError, v.attenuate, values)
        v.expose((False, True))
        v.expose((True, True))
        np.testing.assert_allclose(v.patency, [0.5, 0.5])

    def test_dose_is_integrated_over_a_circumference_before_reducing_network(self):
        box = Chamber()
        v = cross()
        ring = Ring.map(box, outline(box, v), v.sites)
        self.assertLess(ring.offset_mm, 0.55)
        self.assertTrue((np.count_nonzero(ring.weights, axis=1) >= 3).all())
        np.testing.assert_allclose(ring.weights.sum(axis=1), 1.0)
        omega = np.zeros(box.shape)
        for k in range(2):
            xyz = ring.indices[k, 0]
            omega[tuple(xyz)] = 1.0 + k
        expected = 1.0 - ring.weights[:, 0] * (1.0 - np.exp(-np.arange(1.0, 3.0)))
        np.testing.assert_allclose(ring.remaining(omega), expected, atol=1e-14)
        # Averaging the dose would overstate sealing a partially treated rim.
        self.assertTrue(
            (expected > np.exp(-ring.weights[:, 0] * np.array([1.0, 2.0]))).all()
        )
        for device in ("cpu", None):
            m = Readout(ring, shift=7, device=device)
            a = wp.array(
                np.pad(omega, ((0, 0), (0, 0), (7, 0))), dtype=wp.float64, device=device
            )
            np.testing.assert_allclose(m.sample(a), expected, rtol=0.0, atol=1e-14)

    def test_reject_missing_or_distant_sheet_and_invalid_dose(self):
        v = cross()
        box = Chamber()
        mask = outline(box, v)
        for surface, sites in (
            (~np.ones(box.shape, bool), v.sites),
            (mask, v.sites + [0.0, 0.0, 1.0]),
        ):
            self.assertRaises(ValueError, Ring.map, box, surface, sites)
        ring = Ring.map(box, mask, v.sites)
        self.assertRaises(ValueError, ring.remaining, -np.ones(box.shape))
        self.assertRaises(ValueError, ring.remaining, np.full(box.shape, np.nan))
