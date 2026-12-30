"""Isothermal moving ligament extensions borrow no extra thermal mass."""

from unittest import TestCase
from types import SimpleNamespace
import numpy as np
from drillbench.studio.current import Boundary, Chamber, FREE
from drillbench.studio.rf_domain import Tip
from drillbench.studio.rf_contact import ContactMap
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.thermometry import Tissue as T
from drillbench.studio.rf_phase import Mixture
from drillbench.studio.rf_collar import Folding

PARK = Boundary((0.0, 0.0, 17.0), irrigation=0.0)


def setup(*, initial=37, device="cpu"):
    box = Chamber(1 / 3)
    x, y, z = box.xyz
    labels = np.zeros(box.shape, np.int32)
    labels[(abs(x) < 4) & (abs(y) < 4) & (z < 0)] = T.LIGAMENT
    g = SimpleNamespace(labels=labels, z=z.ravel(), box=box, pad=0)
    f = PressureFlow(box, device=device)
    p = ContactMap.at(g, (0, 0, 0.88), Tip("split", 0.0))
    f.geometry((labels > 0) | p.tool, PARK)
    f.advance(controlled(0, 0.001))
    b = Mixture(f)
    b.seed(np.zeros(box.shape))
    b.warm(25.0, initial_c=25.0)
    t = Folding(b, g.labels, initial_c=initial, diameter_mm=1.76)
    return g, t


def step(g, t, power, d):
    p = ContactMap.at(g, (0, 0, 0.88), Tip("split", d))
    f = t.carrier.water
    f.geometry((g.labels != 0) | p.blocked | p.tool, PARK)
    t.attach(p)
    if power:
        a = np.zeros(g.labels.shape)
        a.ravel()[p.owner[len(p.owner) // 2]] = 1
        t.source(a, np.zeros(g.box.shape), 1)
    f.advance(controlled(0, 0.001))
    t.carrier.advance(0.001)
    t.advance(0.001, power)
    return p


class ShapeHeat(TestCase):
    def test_contact_and_release_do_not_create_capacity_energy_or_moisture(self):
        g, t = setup()
        cap = t.field.host_capacity.copy()
        wet = t.limit.numpy()[g.labels > 0].sum()
        for d, w in ((0.88, 30), (0.44, 0), (0, 0), (0.88, 30), (0.88, 30), (0, 0)):
            p = step(g, t, w, d)
            q = t.field
            self.assertTrue((q.capacity.numpy()[p.blocked] == 0).all())
            self.assertFalse(q.omega.numpy()[p.blocked].any())
            self.assertFalse(q.vapor.numpy()[p.blocked].any())
            self.assertFalse((p.blocked & (t.carrier.water.kind.numpy() == FREE)).any())
            np.testing.assert_array_equal(cap, q.host_capacity)
            self.assertEqual(wet, t.limit.numpy()[g.labels > 0].sum())
            self.assertLess(t.report().relative, 1e-8)
        self.assertGreater(t.report().solid_vapor_j, 0)
        self.assertTrue(q.omega.numpy().any())

    def test_same_temperature_everywhere_is_stationary_despite_motion(self):
        g, t = setup(initial=25.0)
        for depth in (0.0, 0.44, 0.88, 0.44, 0.0):
            step(g, t, 0.0, depth)
            r = t.report()
            self.assertEqual(
                (r.residual_j, r.solid_delta_j, r.fluid.liquid_j), (0.0, 0.0, 0.0)
            )
            self.assertFalse(t.field.dose.numpy().any())
            self.assertFalse(t.dry.numpy().any())

    def test_must_block_liquid_before_adding_contact(self):
        g, t = setup()
        p = ContactMap.at(g, (0, 0, 0.88), Tip("split", 0.88))
        with self.assertRaises(ValueError):
            t.attach(p)

    def test_repeat_contact_energy_sequence_on_available_devices(self):
        from drillbench.engine import wp

        def run(device):
            g, t = setup(device=device)
            rows = []
            for d, w in ((0.88, 30), (0.44, 0), (0, 0), (0.88, 30), (0.88, 30), (0, 0)):
                step(g, t, w, d)
                r = t.report()
                self.assertLess(r.relative, 1e-8)
                rows.append(
                    (
                        r.solid_delta_j,
                        r.solid_vapor_j,
                        r.liquid_vapor_j,
                        r.fluid.liquid_j,
                        t.field.omega.numpy().max(),
                    )
                )
            return rows

        cpu = run("cpu")
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        first = run(device)
        np.testing.assert_allclose(cpu, first, atol=1e-10, rtol=1e-8)
        np.testing.assert_array_equal(first, run(device))
