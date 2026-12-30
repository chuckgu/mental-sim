"""Temperature and pressure must share a clock, a surface and one energy ledger."""

from dataclasses import replace
from unittest import TestCase
import math
import numpy as np
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.current import Boundary, FREE, Chamber
from drillbench.studio.enthalpy import Carrier, WATER, BLOOD
from drillbench.studio.thermometry import Tissue as T, PROPERTIES, convection
from drillbench.studio.bioheat import surface_conductance
from drillbench.studio.heat_transfer import Exchange


PARK = Boundary((0.0, 0.0, 17.0), irrigation=0.0)


def sample(
    *,
    device=None,
    pad=0,
    saline=25.0,
    initial=37.0,
    fraction=0.0,
    mixture=None,
    dx=1 / 3,
):
    f = PressureFlow(Chamber(dx), device=device)
    x, y, z = f.box.xyz
    stock = (abs(x) < 3) & (abs(y) < 3) & (z < 0)
    f.geometry(stock, PARK)
    f.advance(controlled(0, 0.001))
    b = Carrier(f)
    b.seed(np.where(f.kind.numpy() == FREE, fraction, 0.0))
    b.warm(saline, initial_c=mixture)
    labels = np.pad(
        stock.astype(np.int32) * int(T.LIGAMENT),
        ((0, 0), (0, 0), (pad, 0)),
        mode="edge",
    )
    # If the column extends below the chamber the added layers are solid.
    thermal = Exchange(b, labels, initial_c=initial, diameter_mm=3.0)
    edge = tuple(np.array(f.box.shape) // 2 - [0, 0, 1])
    return thermal, edge


class Transfer(TestCase):
    def test_equal_and_opposite_flux_at_the_solid_liquid_face(self):
        for fraction in (0.0, 0.7, 1.0):
            t, (x, y, z) = sample(fraction=fraction)
            b = t.carrier
            b.advance(0.001)
            t.advance(0.001, 0.0)
            p = PROPERTIES[T.LIGAMENT]
            dx = b.water.box.pitch
            h = convection(0.0, dx, 3.0)
            q = surface_conductance(p.conductivity, dx, h) * 12 * 0.001
            self.assertAlmostEqual(
                (37 - t.field.temperature.numpy()[x, y, z])
                * p.capacity_j_mm3_k
                * dx**3,
                q,
                places=12,
            )
            self.assertAlmostEqual(
                (b.heat.temperature.numpy()[x, y, z + 1] - 25)
                * dx**3
                * ((1 - fraction) * WATER + fraction * BLOOD),
                q,
                places=12,
            )
            r = t.report()
            self.assertLess(r.relative, 1e-6)
            self.assertGreater(r.fluid.liquid_j, 0)
            self.assertLess(r.solid_delta_j, 0)
            self.assertEqual(t.field.omega.numpy().max(), 0.0)

    def test_no_power_and_uniform_temperature_is_exact(self):
        t, _ = sample(saline=37.0, device="cpu", pad=5)
        for _ in range(3):
            t.carrier.advance(0.001)
            t.advance(0.001, 0.0)
        self.assertEqual(t.report().relative, 0.0)
        self.assertEqual(t.field.dose.numpy().sum(), 0.0)
        np.testing.assert_array_equal(t.field.temperature.numpy(), 37.0)

    def test_tangential_speed_sets_exchange_not_normal_speed(self):
        for a in range(3):
            t, (x, y, z) = sample()
            f = t.carrier.water
            speed = np.zeros((*f.box.shape, 3), np.float32)
            speed[..., a] = 800.0
            f.face.assign(speed)
            t.advance(0.001, 0.0)
            h = convection(800.0 if a != 2 else 0.0, f.box.pitch, 3.0)
            g = surface_conductance(0.47, f.box.pitch, h)
            self.assertAlmostEqual(t.field.faces.numpy()[x, y, z, 2], g, places=12)

    def test_current_split_with_both_evaporation_and_post_pulse_cooling(self):
        t, (x, y, z) = sample(pad=6)
        f = t.carrier.water
        tissue = np.zeros(t.field.shape)
        tissue[x, y, z + 6] = 1.0
        water = np.zeros(f.box.shape)
        water[x, y, z + 1] = 1.0
        t.source(tissue, water, 0.35)
        for i in range(16):
            t.carrier.advance(0.001)
            t.advance(0.001, 20.0 if i < 8 else 0.0)
            if i == 7:
                omega = t.field.omega.numpy().max()
        r = t.report()
        self.assertLess(r.relative, 1e-6)
        self.assertAlmostEqual(r.tissue_j, 0.35 * 0.16)
        self.assertAlmostEqual(r.saline_j, 0.65 * 0.16)
        self.assertGreater(r.solid_vapor_j, 0.0)
        self.assertGreater(r.liquid_vapor_j, 0.0)
        self.assertGreater(t.field.omega.numpy().max(), omega)
        self.assertLessEqual(t.field.temperature.numpy().max(), 100.0)
        self.assertLessEqual(t.carrier.heat.temperature.numpy().max(), 100.0)
        self.assertEqual(t.field.omega.numpy()[x, y, z + 7], 0.0)

    def test_moving_obstacle_and_reverse_pressure_do_not_discard_heat(self):
        from drillbench.studio.hydraulics import Supply

        t, _ = sample(pad=4, mixture=53.0, fraction=0.26)
        b = t.carrier
        f = b.water
        stock = t.labels[:, :, 4:] != 0
        for z, h, v in ((1.75, 50.0, -40.0), (2.0, 60.0, None), (17.0, 0.0, None)):
            f.geometry(stock, replace(PARK, tip=(0.0, 0.0, z), mouth=(4.0, 0.0, 3.0)))
            for _ in range(4):
                q = f.drive(Supply(height_cm=h, vacuum_mmhg=v))
                b.advance(q.dt_s)
                t.advance(q.dt_s, 0.0)
            self.assertLess(t.report().relative, 1e-6)
        r = t.report()
        self.assertGreater(r.fluid.displaced_j, 0.0)
        self.assertGreater(r.fluid.returned_j, 0.0)
        self.assertGreater(r.fluid.reverse_j, 0)
        self.assertLess(b.report().volume_error, 1e-6)

    def test_refuse_double_booked_cells_bad_clock_and_invalid_sources(self):
        t, _ = sample()
        b = t.carrier
        with self.assertRaises(ValueError):
            Exchange(b, np.full(b.water.box.shape, T.VESSEL), diameter_mm=3.0)
        with self.assertRaises(ValueError):
            Exchange(b, np.full(b.water.box.shape, T.BLOOD), diameter_mm=3.0)
        with self.assertRaises(ValueError):
            Exchange(b, t.labels, diameter_mm=-1.0)
        for dt, w in ((0.001, 1.0), (0.001, -1.0), (0.002, 0.0), (math.nan, 0.0)):
            with self.assertRaises(ValueError):
                t.advance(dt, w)
        with self.assertRaises(ValueError):
            t.source(t.labels, t.labels, 0.5)
        with self.assertRaises(ValueError):
            t.source(t.labels, np.zeros(t.labels.shape), 0.5)
        with self.assertRaises(ValueError):
            t.source(t.labels, t.labels == 0, 1.1)

    def test_do_not_accept_energy_after_the_saline_layer_was_covered(self):
        t, (i, j, k) = sample()
        f = t.carrier.water
        a = np.zeros(t.field.shape)
        a[i, j, k] = 1.0
        b = np.zeros(f.box.shape)
        b[i, j, k + 1] = 1.0
        t.source(a, b, 0.35)
        f.geometry(t.labels != 0, replace(PARK, tip=(0.0, 0.0, 1.5)))
        f.advance(controlled(0, 0.001))
        t.carrier.advance(0.001)
        t.advance(0.001, 20.0)
        with self.assertRaisesRegex(RuntimeError, "lost source"):
            t.report()

    def test_accepted_source_is_repeatable_after_multiple_pressure_steps(self):
        def one():
            t, (i, j, k) = sample(pad=8)
            f = t.carrier.water
            a = np.zeros(t.field.shape)
            a[i, j, k + 8] = 1.0
            b = np.zeros(f.box.shape)
            b[i, j, k + 1] = 1.0
            t.source(a, b, 0.35)
            for _ in range(5):
                f.advance(controlled(50.0, 0.001))
                t.carrier.advance(0.001)
                t.advance(0.001, 10.0)
            return t.report(), t.field.omega.numpy(), t.carrier.heat.temperature.numpy()

        a = one()
        b = one()
        self.assertEqual(a[0], b[0])
        for x, y in zip(a[1:], b[1:], strict=True):
            np.testing.assert_array_equal(x, y)

    def test_disks_cover_only_the_specified_fraction_of_the_wet_upper_face(self):
        for blocked in (0.0, 0.25, 1.0):
            t, (x, y, z) = sample()
            area = np.zeros(t.labels.shape)
            area[x, y, z] = blocked
            t.cover(area)
            t.advance(0.001, 0.0)
            g = t.field.faces.numpy()
            self.assertAlmostEqual(
                g[x, y, z, 2], (1.0 - blocked) * g[x + 1, y, z, 2], places=12
            )
            self.assertAlmostEqual(g[x, y, z, 0], g[x + 1, y, z, 0], places=12)
            self.assertLess(t.report().relative, 1e-6)
            t.cover(None)
            t.advance(0.001, 0.0)
            self.assertAlmostEqual(
                t.field.faces.numpy()[x, y, z, 2], g[x + 1, y, z, 2], places=12
            )
            area[x, y, z] = -0.01
            self.assertRaises(ValueError, t.cover, area)
            area[x, y, z] = 1.1
            self.assertRaises(ValueError, t.cover, area)

    def test_immobile_water_inside_backing_is_conducting_without_tissue_reaction(self):
        t, (x, y, z) = sample(pad=6)
        labels = t.labels.copy()
        labels[x, y, 1] = T.WATER
        b = t.carrier
        q = Exchange(b, labels, initial_c=70.0, diameter_mm=3.0)
        tissue = np.zeros(q.field.shape)
        tissue[x, y, 2] = 1.0
        wet = np.zeros(b.water.box.shape)
        q.source(tissue, wet, 1.0)
        for _ in range(3):
            b.advance(0.001)
            q.advance(0.001, 10.0)
        self.assertGreater(q.field.temperature.numpy()[x, y, 1], 70.0)
        self.assertEqual(q.field.omega.numpy()[x, y, 1], 0.0)
        self.assertEqual(q.field.dose.numpy()[x, y, 1], 0.0)
        self.assertLess(q.report().relative, 1e-6)
        tissue[x, y, 1] = 1.0
        self.assertRaises(ValueError, q.source, tissue, wet, 1.0)
        labels[x, y, -10] = T.WATER
        with self.assertRaises(ValueError):
            Exchange(b, labels, diameter_mm=3.0)
