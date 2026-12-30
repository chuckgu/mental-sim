"""Moving-boundary heat balance. No policy or GPU fixture is used here."""

from unittest import TestCase
from dataclasses import replace
import math
import numpy as np

from drillbench.studio.drill_heat import (
    Bath,
    Domain,
    Spec,
    WATER_C,
    PORE_J,
    box_gain,
    Metrics,
    branch,
)
from drillbench.studio.drill_source import Passage


def coupon(nz, *, dt=0.001, levels=(), actions=()):
    """1 mm cells, from canal to outer free surface."""
    p = Passage((1, 1, nz), 1.0, levels)
    for cuts in actions:
        a = np.array(cuts).reshape(-1, 3)
        p.add(dt, a[:, 0].astype(int), a[:, 1], a[:, 2])
    return p.finish(np.full(p.shape, 2), {})


def spec(**kw):
    base = Spec(
        bone=1.0,
        other_to_water=0.0,
        free_water=0.0,
        bath=Bath(surface_w_m2k=0.0, volume_ml=0.0, flow_ml_min=0.0),
    )
    return replace(base, **kw)


class Removal(TestCase):
    def test_removed_sensible_enthalpy_does_not_follow_the_surviving_solid(self):
        record = coupon(1, actions=([(0, 0.2, 7.5)], [(0, 0.4, 0.0)]))
        d = Domain.uniform(
            (1, 1, 1), 1.0, capacity=0.5, conductivity=0.001, spec=spec()
        )
        history = d.advance(record, 0, 2)
        self.assertAlmostEqual(d.t.item(), 52.0)
        self.assertAlmostEqual(d.left.item(), 0.4)
        self.assertAlmostEqual(d.ledger()["input_j"], 7.5)
        self.assertAlmostEqual(d.ledger()["chips_j"], 4.5)
        self.assertAlmostEqual(d.ledger()["stored_j"], 3.0)
        np.testing.assert_allclose(history[:, 0], [52.0, 52.0])
        self.assertLess(abs(d.ledger()["error_j"]), 1.0e-12)

    def test_preheated_cell_lost_without_new_work(self):
        d = Domain.uniform(
            (1, 1, 2), 1.0, capacity=0.125, conductivity=0.01, spec=spec()
        )
        d.t[0, 0, 1] += 16.0
        record = coupon(2, actions=([(1, 1.0, 0.0)],))
        d.advance(record, 0, 1)
        self.assertEqual(d.ledger()["chips_j"], 2.0)
        self.assertEqual(d.ledger()["stored_j"], 0.0)
        self.assertEqual(d.left[0, 0, 1], 0.0)
        self.assertEqual(d.t[0, 0, 0], 37.0)

    def test_signed_energy_when_cold_face_is_cut(self):
        record = coupon(2, actions=([], [(1, 1.0, 0.0)]))
        params = spec(bath=Bath(1000.0, 0.0, 0.0))
        d = Domain.from_layers(record.layers, 1.0, params)
        d.advance(record, 0, 2)
        q = d.ledger()
        self.assertLess(q["chips_j"], 0.0)
        self.assertGreater(q["to_air_j"], 0.0)
        self.assertEqual(q["effluent_j"], 0.0)
        self.assertLess(abs(q["error_j"]), 1.0e-12)

    def test_branches_use_only_their_fraction_of_work_and_clock(self):
        # A 1 mm cube loses a quarter of its volume in each step.
        record = coupon(
            1,
            dt=0.01,
            levels=(0.875, 0.625),
            actions=([(0, 0.25, 0.01)], [(0, 0.25, 0.05)], [(0, 0.25, 200.0)]),
        )
        d = Domain.from_layers(record.layers, 1.0, spec())
        a, b = branch(record, d, post_s=0.10, cool_step_s=0.01)
        self.assertAlmostEqual(a["at_s"], 0.005)
        self.assertAlmostEqual(b["at_s"], 0.015)
        for x, t, j in ((a, 0.875, 0.005), (b, 0.625, 0.035)):
            self.assertAlmostEqual(x["depth_mm"], t)
            self.assertAlmostEqual(x["end"]["input_j"], j)
            self.assertAlmostEqual(x["stop"]["input_j"], j)
            self.assertAlmostEqual(x["end"]["error_j"], 0.0, 11)
        self.assertLess(a["canal_c"], b["canal_c"])

    def test_latent_heat_is_limited_in_retained_and_detached_cells(self):
        record = coupon(1, actions=([(0, 0.5, 64.0)], [(0, 0.25, 2.0)]))
        d = Domain.uniform(
            (1, 1, 1), 1.0, capacity=1.0, conductivity=0.01, spec=spec(free_water=0.1)
        )
        d.advance(record, 0, 2)
        self.assertAlmostEqual(d.ledger()["vapor_j"], PORE_J * 0.1)
        self.assertAlmostEqual(d.latent.item(), 0.0)
        self.assertGreater(d.t.item(), 100.0)
        self.assertAlmostEqual(d.ledger()["error_j"], 0.0, 10)
        # No heating in the first half -> removed material also loses its water.
        r = coupon(1, actions=([(0, 0.5, 0.0)], [(0, 0.1, 34.0)]))
        u = Domain.uniform(
            (1, 1, 1), 1.0, capacity=1.0, conductivity=0.01, spec=spec(free_water=0.1)
        )
        u.advance(r, 0, 2)
        self.assertAlmostEqual(u.ledger()["vapor_j"], PORE_J * 0.05)
        self.assertAlmostEqual(u.ledger()["error_j"], 0.0, 10)

    def test_exchange_is_conservative_even_with_a_sliver(self):
        tape = coupon(3, actions=([(2, 0.99999999, 0.07)], [(1, 0.99, 0.125)], []))
        cfg = spec(bone=0.15, other_to_water=0.5, bath=Bath(1000.0, 2.0, 150.0))
        d = Domain.from_layers(tape.layers, 1.0, cfg)
        d.advance(tape, 0, 3)
        d.cool(0.8, 0.002)
        q = d.ledger()
        self.assertLess(abs(q["error_j"]), 1.0e-10)
        self.assertGreater(q["to_water_j"], 0.0)
        self.assertGreater(q["water_j"], 0.0)
        self.assertGreater(q["effluent_j"], 0.0)
        self.assertEqual(q["to_air_j"], 0.0)
        self.assertAlmostEqual(q["tool_j"], 0.195 * 0.85 * 0.5)
        self.assertTrue(np.all(d.t >= 25))
        self.assertTrue(np.all(d.t < 100))

    def test_conduction_of_unequal_materials_does_not_create_energy(self):
        rng = np.random.default_rng(6)
        d = Domain.from_layers(rng.integers(0, 3, size=(9, 12, 8)), 0.2, spec())
        d.t[...] = rng.uniform(33, 60, d.t.shape)
        before = d.ledger()["stored_j"]
        d.cool(0.20, 0.001)
        self.assertGreater(d.t.min(), 33.0)
        self.assertLess(d.t.max(), 60.0)
        self.assertAlmostEqual(d.ledger()["stored_j"], before, 10)

    def test_bad_arrays_and_reversed_cuts_cannot_reach_native_memory(self):
        record = coupon(2, actions=([(1, 0.5, 0.01)],))
        d = Domain.from_layers(record.layers, 1.0, spec())
        for bad in (
            dict(cells=np.array([-1])),
            dict(cells=np.array([2], np.int32)),
            dict(dt=np.array([float("nan")])),
            dict(left=np.array([-1.0])),
            dict(offsets=np.array([0, 20])),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                d.advance(replace(record, **bad), 0, 1)
        d.advance(record, 0, 1)
        with self.assertRaises(ValueError):
            d.advance(replace(record, left=np.array([0.9])), 0, 1)

    def test_invalid_medium(self):
        for h, volume, flow in (
            (1000.0, 0.0, 150.0),
            (-3.0, 2.0, 0.0),
            (math.inf, 0.0, 0.0),
        ):
            with self.assertRaises(ValueError):
                Bath(h, volume, flow)
        for kw in (
            dict(bone=-0.1),
            dict(bone=1.2),
            dict(free_water=0.07, other_to_water=0.3),
        ):
            with self.assertRaises(ValueError):
                spec(**kw)


class Water(TestCase):
    def test_ten_watt_well_mixed_limit_and_transient(self):
        self.assertAlmostEqual(box_gain(10.0, 2.0, 150.0, 50.0), 0.9632, 3)
        self.assertAlmostEqual(box_gain(10.0, 2.0, 0.0, 1.0), 1.204, 3)
        for flow in [150.0, 0.0]:
            d = Domain.uniform(
                (1, 1, 1),
                1.0,
                capacity=0.5,
                conductivity=0.01,
                spec=spec(bone=0.0, other_to_water=1.0, bath=Bath(0.0, 2.0, flow)),
            )
            tape = coupon(1, dt=0.1, actions=[[(0, 0.001, 1.0)]] * 10)
            d.advance(tape, 0, 10)
            q = d.ledger()
            self.assertAlmostEqual(
                q["water_j"] / (2 * WATER_C), box_gain(10.0, 2.0, flow, 1.0), 11
            )
            self.assertAlmostEqual(q["effluent_j"] + q["water_j"], 10.0, 11)
            self.assertAlmostEqual(q["error_j"], 0.0, 11)
            self.assertEqual(q["tool_j"], 0.0)

    def test_thresholds_are_interpolated_and_tail_is_reported(self):
        m = Metrics(37.0, 25.0)
        # initial at 37 °C, 1 s at 41, 2 s at 49, 4 s at 45
        m.extend(
            np.array([1.0, 1.0, 2.0]),
            np.array(
                [
                    [41.0, 80.0, 25.0, 0.0],
                    [49.0, 95.0, 26.0, 2.0],
                    [45.0, 70.0, 25.0, 1.0],
                ]
            ),
        )
        r = m.read()
        self.assertAlmostEqual(r["above_43_s"], 2.75)
        self.assertAlmostEqual(r["above_47_s"], 1.25)
        self.assertEqual(r["canal_c"], 49.0)
        self.assertEqual(r["peak_s"], 2.0)
        self.assertTrue(r["open_43"])
        self.assertFalse(r["open_47"])


class WaterCoupling(TestCase):
    def test_source_to_water_includes_the_remainder_without_double_counting(self):
        cfg = Spec(bath=Bath(0.0, 2.0, 0.0), bone=0.15, free_water=0.0)
        self.assertEqual(cfg.other_to_water, 1.0)
        record = coupon(2, actions=([(1, 0.25, 2.0)],))
        d = Domain.from_layers(record.layers, 1.0, cfg)
        d.advance(record, 0, 1)
        q = d.ledger()
        self.assertAlmostEqual(q["water_j"], 1.7, 12)
        self.assertEqual(q["tool_j"], 0.0)
        self.assertAlmostEqual(q["stored_j"] + q["chips_j"], 0.3, 12)
        self.assertLess(abs(q["error_j"]), 1.0e-10)

    def test_surface_coefficient_changes_only_on_stop(self):
        record = coupon(2, actions=([(1, 0.5, 0.18)],))
        a = Domain.from_layers(
            record.layers, 1.0, Spec(bath=Bath(3000.0, 2.0, 150.0, after_w_m2k=0.0))
        )
        b = Domain.from_layers(
            record.layers, 1.0, Spec(bath=Bath(3000.0, 2.0, 150.0, after_w_m2k=4500.0))
        )
        a.advance(record, 0, 1)
        b.advance(record, 0, 1)
        self.assertEqual(a.ledger(), b.ledger())
        a.cool(0.5, 0.002)
        b.cool(0.5, 0.002)
        self.assertGreater(a.ledger()["stored_j"], b.ledger()["stored_j"])
        self.assertLess(abs(b.ledger()["error_j"]), 1.0e-10)
        with self.assertRaises(ValueError):
            Bath(3000.0, 2.0, 150.0, after_w_m2k=-1.0)

    def test_zero_power_control_cools_without_adding_work(self):
        record = coupon(2, levels=(1.8,), actions=([(1, 0.5, 200.0)],))
        cfg = Spec(bath=Bath(10000.0, 2.0, 150.0, after_w_m2k=4500.0), heat_scale=0.0)
        (out,) = branch(record, Domain.from_layers(record.layers, 1.0, cfg))
        self.assertEqual(out["canal_c"], 37.0)
        self.assertLess(out["last_c"], 37.0)
        self.assertEqual(out["end"]["input_j"], 0.0)
        self.assertEqual(out["end"]["vapor_j"], 0.0)
        self.assertLess(abs(out["end"]["error_j"]), 1.0e-10)

    def test_gross_work_in_burr_and_its_release_are_not_two_sinks(self):
        tape = coupon(2, actions=([(1, 0.01, 0.01)],))
        for b, ratio in (
            (Bath(3000.0, 2.0, 150.0), 1.0),
            (Bath(1000.0, 2.0, 0.0), 0.5),
            (Bath(10.0, 0.0, 0.0), 0.0),
        ):
            cfg = Spec(bath=b, bone=0.15, other_to_water=ratio)
            d = Domain.from_layers(tape.layers, 1.0, cfg)
            d.advance(tape, 0, 1)
            q = d.ledger()
            self.assertAlmostEqual(q["to_bone_j"] + q["to_burr_j"], q["input_j"])
            self.assertAlmostEqual(q["burr_to_water_j"], q["to_burr_j"] * ratio)
            self.assertAlmostEqual(q["tool_j"], q["to_burr_j"] - q["burr_to_water_j"])
            self.assertAlmostEqual(
                q["wall_j"], q["to_water_j"] - q["burr_to_water_j"] + q["to_air_j"]
            )
            self.assertAlmostEqual(q["bone_error_j"], 0.0, 11)

    def test_heat_record_does_not_depend_on_cut_cell_order(self):
        actions = [
            [(1, 0.5, 0.002), (2, 0.45, 0.005), (3, 0.01, 0.04)],
            [(1, 0.2, 0.007), (2, 0.27, 0.01), (3, 0.87, 0.06)],
        ]
        a, b = (coupon(4, actions=t) for t in (actions, [r[::-1] for r in actions]))
        x = Domain.from_layers(a.layers, 1.0, Spec(bath=Bath(4500.0, 2.0, 150.0)))
        y = x.copy()
        x.advance(a, 0, 2)
        y.advance(b, 0, 2)
        np.testing.assert_allclose(x.t, y.t, rtol=1.0e-14)
        self.assertAlmostEqual(x.ledger()["chips_j"], y.ledger()["chips_j"], 12)
