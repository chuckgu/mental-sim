"""The power split is an output, determined by the electrode and the bath."""

from types import SimpleNamespace
from unittest import TestCase
import numpy as np
from drillbench.studio.current import Boundary, Chamber, FREE
from drillbench.studio.rf_contact import ContactMap
from drillbench.studio.rf_domain import Tip
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.thermometry import Tissue as T
from drillbench.studio.rf_phase import Mixture
from drillbench.studio.rf_exchange import Electrical

PARK = Boundary((0.0, 0.0, 17.0), irrigation=0.0)


def setup(shape="split", depth=0.0, factor=1, blood=0.0, initial=37.0, device="cpu"):
    box = Chamber(1 / 3)
    x, y, z = box.xyz
    pad = 6
    labels = np.zeros((*box.shape[:2], box.shape[2] + pad), np.int32)
    z = z.ravel()[0] + np.arange(-pad, box.shape[2]) * box.pitch
    surface = -20 / 3
    labels[(abs(x) < 4) & (abs(y) < 4) & (z < surface)] = T.LIGAMENT
    labels[(labels != 0) & (z < surface - 1)] = T.FAT
    labels[(labels != 0) & (z < -8.4) & (y > 0.7)] = T.WATER
    labels[(labels != 0) & (z < -8.4) & (y < -0.7)] = T.NERVE
    g = SimpleNamespace(labels=labels, z=z, box=box, pad=pad)
    p = ContactMap.at(g, (0.0, 0, surface + 0.88), Tip(shape, depth))
    f = PressureFlow(box, device=device)
    f.geometry((labels[:, :, pad:] > 0) | p.tool | p.blocked, PARK)
    f.advance(controlled(0, 0.001))
    b = Mixture(f)
    b.seed(np.where(f.kind.numpy() == FREE, blood, 0.0))
    b.warm(25.0)
    t = Electrical(b, g.labels, initial_c=initial, diameter_mm=1.76, factor=factor)
    t.attach(p)
    return t


def advance(t, w, n=1):
    for _ in range(n):
        t.carrier.advance(0.001)
        t.advance(0.001, w)


class Coupling(TestCase):
    def test_tissue_share_computed_from_contact_not_declared(self):
        shares = []
        for d in (0.0, 0.88):
            t = setup(depth=d, factor=2)
            with self.assertRaises(ValueError):
                t.source(None, None, 0.35)
            advance(t, 20)
            r = t.report()
            self.assertLess(r.relative, 1.0e-8)
            self.assertAlmostEqual(r.saline_j + r.tissue_j + r.csf_j, 0.02)
            self.assertGreater(r.csf_j, 0.0)
            shares.append(r.tissue_j / 0.02)
            self.assertGreater(r.saline_j, 0.0)
            self.assertEqual(t.audit()["evaluations"], 1)
            self.assertAlmostEqual(
                t.audit()["nerve_j"],
                0.02 * t.field.share.numpy()[t.labels == T.NERVE].sum(),
            )
        self.assertGreater(shares[1], shares[0])
        self.assertTrue(all(0 < s < 1 for s in shares))

    def test_recompute_on_pulse_dryness_and_twenty_milliseconds(self):
        t = setup()
        advance(t, 0.01, 20)
        self.assertEqual(t.audit()["evaluations"], 1)
        advance(t, 0.01)
        self.assertEqual(t.audit()["evaluations"], 2)
        advance(t, 0.0, 2)
        advance(t, 0.01)
        self.assertEqual(t.audit()["evaluations"], 3)
        # Remove the exact water reserve of one parcel, without changing
        # geometry. This is a clock test only, with no energy audit.
        v = t.field.vapor.numpy().copy()
        dry = t.dry.numpy().copy()
        ind = np.unravel_index(
            (t.field.share.numpy() * (t.labels == T.LIGAMENT)).argmax(), t.labels.shape
        )
        v[ind] = t.limit.numpy()[ind]
        dry[ind] = 1
        t.field.vapor.assign(v)
        t.dry.assign(dry)
        t.changed.fill_(1)
        advance(t, 0.01)
        self.assertEqual(t.audit()["evaluations"], 4)
        self.assertEqual(t.audit()["events"], 1)

    def test_blood_fraction_changes_impedance_and_no_power_skips_solver(self):
        r = []
        for c in (0.0, 1.0):
            t = setup(blood=c)
            advance(t, 0)
            self.assertEqual(t.audit()["evaluations"], 0)
            self.assertEqual(t.report().tissue_j, 0.0)
            advance(t, 10.0)
            r.append(t.audit()["last_ohm"])
            self.assertLess(t.report().relative, 1.0e-8)
        self.assertGreater(r[1], r[0])

    def test_reseat_invalidates_the_cached_solution(self):
        t = setup(depth=0.44)
        advance(t, 0.05)
        p = t.patch
        t.attach(None)
        with self.assertRaises(ValueError):
            t.advance(0.001, 0.05)
        t.attach(p)
        advance(t, 0.05)
        self.assertEqual(t.audit()["evaluations"], 2)
        self.assertLess(t.report().relative, 1e-8)
