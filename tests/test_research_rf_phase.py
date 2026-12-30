"""Latent heat may travel out of the window, but cannot be created twice."""

from unittest import TestCase

import numpy as np

from drillbench.studio.current import Boundary, Chamber, FREE
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.rf_domain import reserve
from drillbench.studio.rf_phase import Mixture, PhaseExchange
from drillbench.studio.thermometry import Tissue as T

PARK = Boundary((0.0, 0.0, 17.0), irrigation=0.0)


def fixture(*, mixture=0.0, initial=100.0, pad=2, device="cpu"):
    f = PressureFlow(Chamber(1 / 3), device=device)
    x, y, z = f.box.xyz
    bed = (abs(x) < 3) & (abs(y) < 3) & (z < 0)
    f.geometry(bed, PARK)
    f.advance(controlled(0, 0.001))
    b = Mixture(f)
    b.seed(np.where(f.kind.numpy() == FREE, mixture, 0.0))
    b.warm(25.0, initial_c=initial)
    labels = np.pad(
        bed.astype(np.int32) * int(T.FAT), ((0, 0), (0, 0), (pad, 0)), mode="edge"
    )
    edge = tuple(np.array(f.box.shape) // 2 - [0, 0, 1])
    wall = (*edge[:2], edge[2] + pad)
    liquid = (*edge[:2], edge[2] + 1)
    t = PhaseExchange(b, labels, initial_c=initial, diameter_mm=1.76)
    return t, wall, liquid


def pulse(t, wall, liquid, share):
    a = np.zeros(t.labels.shape)
    b = np.zeros(t.carrier.water.box.shape)
    a[wall] = b[liquid] = 1
    t.source(a, b, share)


def advance(t, watts):
    t.carrier.advance(0.001)
    t.advance(0.001, watts)


class Inventory(TestCase):
    def test_fat_runs_out_and_stays_dry(self):
        t, s, wet = fixture(initial=25)
        pulse(t, s, wet, 1.0)
        limit = reserve(t.labels, t.field.dx)[s]
        self.assertLess(limit, 0.02)
        advance(t, 20)
        self.assertAlmostEqual(t.field.vapor.numpy()[s], limit, places=13)
        self.assertTrue(t.dry.numpy()[s])
        cap = t.field.host_capacity[s]
        self.assertAlmostEqual(
            t.field.temperature.numpy()[s], 25 + (0.020 - limit) / cap, places=9
        )
        for _ in range(3):
            advance(t, 0)
        r = t.report()
        self.assertLess(r.relative, 1e-9)
        self.assertAlmostEqual(r.solid_vapor_j, limit, places=13)
        self.assertEqual(t.field.vapor.numpy()[s], limit)
        self.assertTrue(np.isfinite(t.field.omega.numpy()).all())
        self.assertEqual(t.field.omega.numpy()[(*s[:2], s[2] + 1)], 0)

    def test_free_liquid_plateau_is_not_an_infinite_reservoir(self):
        for c in (0.0, 0.5, 1.0):
            t, s, wet = fixture(mixture=c)
            pulse(t, s, wet, 0.0)
            cell = (*s[:2], s[2] + 1)
            avail = reserve(np.array([T.WATER, T.BLOOD]), t.field.dx)
            latent = (1 - c) * avail[0] + c * avail[1]
            advance(t, 40)
            r = t.report()
            self.assertAlmostEqual(t.field.temperature.numpy()[cell], 100.0)
            self.assertFalse(t.dry.numpy()[cell])
            self.assertAlmostEqual(r.liquid_latent_j, 0.04, places=11)
            self.assertGreater(t.carrier.heat.temperature.numpy()[wet], 100.0)
            # The second step might cross the limit depending on the mixture.
            advance(t, 40)
            advance(t, 40)
            self.assertTrue(t.dry.numpy()[cell])
            self.assertGreater(t.field.temperature.numpy()[cell], 100.0)
            self.assertAlmostEqual(t.latent.numpy()[cell], latent, places=11)
            self.assertEqual(t.field.vapor.numpy()[cell], 0)
            self.assertLess(t.report().relative, 1e-9)

    def test_equilibrium_releases_latent_energy_during_cooling(self):
        t, s, wet = fixture(initial=25)
        pulse(t, s, wet, 0.0)
        advance(t, 40)
        a = t.report()
        self.assertGreater(a.liquid_latent_j, 0.01)
        for _ in range(8):
            advance(t, 0)
        b = t.report()
        self.assertGreater(b.liquid_condensed_j, 0)
        self.assertLess(b.liquid_latent_j, a.liquid_latent_j)
        self.assertAlmostEqual(
            b.liquid_vapor_j - b.liquid_condensed_j, b.liquid_latent_j, places=10
        )
        self.assertLess(b.relative, 1e-9)

    def test_closing_over_hot_mixture_books_latent_enthalpy_once(self):
        t, s, wet = fixture(initial=25)
        pulse(t, s, wet, 0.0)
        advance(t, 40)
        f = t.carrier.water
        bed = t.labels[:, :, t.pad :] > 0
        block = bed.copy()
        block[wet] = True
        f.geometry(block, PARK)
        f.advance(controlled(0, 0.001))
        advance(t, 0)
        r = t.report()
        self.assertAlmostEqual(r.liquid_latent_j, 0)
        self.assertGreater(r.fluid.storage_j, 0.039)
        self.assertLess(r.relative, 1e-9)
        f.geometry(bed, PARK)
        f.advance(controlled(0, 0.001))
        advance(t, 0)
        self.assertLess(t.report().relative, 1e-9)

    def test_zero_power_is_an_exact_sham(self):
        t, s, wet = fixture(initial=25)
        pulse(t, s, wet, 0.35)
        advance(t, 0)
        r = t.report()
        self.assertEqual(
            (r.residual_j, r.liquid_vapor_j, r.solid_vapor_j), (0.0, 0.0, 0.0)
        )
        self.assertFalse(t.field.omega.numpy().any())
        self.assertFalse(t.field.dose.numpy().any())
        self.assertFalse(t.dry.numpy().any())

    def test_dry_pocket_replaced_by_flow_exports_sensible_and_latent_energy(self):
        t, s, wet = fixture(initial=25, pad=0)
        f = t.carrier.water
        outlet = (f.box.shape[0] - 2, wet[1], wet[2])
        self.assertTrue(np.all(f.kind.numpy()[1:-1, wet[1], wet[2]] == FREE))
        pulse(t, s, outlet, 0.0)
        for _ in range(3):
            advance(t, 40)
        self.assertTrue(t.dry.numpy()[outlet])
        a = t.report()
        self.assertGreater(a.liquid_latent_j, 0.08)
        t.changed.zero_()
        speed = np.zeros((*f.box.shape, 3), dtype=np.float32)
        types = np.zeros(speed.shape, dtype=np.int32)
        speed[:-1, wet[1], wet[2], 0] = 1000 / 3
        types[0, wet[1], wet[2], 0] = -1
        types[outlet + (0,)] = 2
        f.face.assign(speed)
        f.ports.assign(types)
        advance(t, 0)
        b = t.report()
        self.assertFalse(t.dry.numpy()[outlet])
        self.assertGreater(t.changed.numpy()[0], 0)
        self.assertGreater(b.fluid.portal_j, 0.06)
        self.assertLess(b.liquid_latent_j, a.liquid_latent_j)
        self.assertLess(b.relative, 1e-9)

    def test_redistribution_in_a_boiling_bath_cannot_overdraw_any_neighbour(self):
        t, s, wet = fixture()
        pulse(t, s, wet, 1)
        advance(t, 20)
        for _ in range(3):
            advance(t, 0)
        spent = t.field.vapor.numpy()
        self.assertGreater(t.report().solid_vapor_j, spent[s])
        self.assertTrue(np.all(spent <= reserve(t.labels, t.field.dx)))
