"""Continuous motion of a separate suction tube in the submerged /3 task."""

from dataclasses import replace
import math
import unittest

import numpy as np

from drillbench.studio.lamina import Experiment, TOP, RADIUS, specimen
from drillbench.studio.lavage import (
    Observation,
    Suction,
    controller,
    Lavage,
    DEFAULT_ACCESS,
    _floor_summary,
    evaluate,
    recovery,
)
from drillbench.studio.bath import Bath
from drillbench.studio.wet import irrigate, ACCESS_TASK, MIXED
from drillbench.studio.cannula import Cannula, PORTAL, shaft_gap, intercept, Roof


class SweptTube(unittest.TestCase):
    def test_two_clear_endpoints_cannot_skip_rotating_shaft(self):
        tube = Cannula()
        tip = (0.0, 0.03, -3.0)
        goal = (-5.6, 1.5, 3.4)
        for step in range(300):
            tube.move(0.001, goal, tip, tip, None)
            if step == 99:
                self.assertNotEqual(tube.mouth, goal)
        self.assertAlmostEqual(math.dist(tip[:2], tube.mouth[:2]), 1.98, places=7)
        self.assertGreater(tube.mouth[0], 0.0)
        self.assertAlmostEqual(shaft_gap(tube.mouth, tip), 0.0, places=7)
        self.assertEqual(tube.contacts, 1)
        self.assertGreater(tube.contact_s, 0.2)
        self.assertLess(tube.contact_s, 0.23)
        self.assertFalse(tube.failed)
        tube.move(0.001, PORTAL, tip, tip, None)
        self.assertGreater(shaft_gap(tube.mouth, tip), 0.0)
        tube.move(0.1, goal, tip, tip, None)
        self.assertEqual(tube.contacts, 2)

    def test_three_mm_takes_at_least_sixty_ms(self):
        tube = Cannula()
        tip = (0.0, 0.0, -3.0)
        goal = tuple(np.array(PORTAL) + (0, -3, 0))
        for i in range(60):
            tube.move(0.001, goal, tip, tip, None)
            self.assertLessEqual(math.dist(PORTAL, tube.mouth), 0.05 * (i + 1) + 1e-9)
            if i < 59:
                self.assertNotEqual(tube.mouth, goal)
        np.testing.assert_allclose(tube.mouth, goal, rtol=0.0, atol=1e-8)
        self.assertEqual(tube.contacts, 0)

    def test_moving_burr_hits_stationary_tube_between_clear_samples(self):
        tip = (2.0, 0.0, 1.0)
        tube = Cannula(mouth=(0.0, 2.2, 1.0))
        tube.move(0.1, tube.mouth, tip, (-2.0, 0.0, 1.0), None)
        self.assertTrue(tube.failed)
        self.assertLess(tube.failure_s, 0.05)
        self.assertEqual(tube.cause, "burr")
        self.assertEqual(tube.contacts, 1)

    def test_tube_stops_at_rim_of_burr_not_at_its_centre(self):
        tube = Cannula(mouth=(2.2, 0.0, 4.0))
        tip = (0.0, 0.0, 1.0)
        tube.move(0.1, (2.2, 0.0, -1.0), tip, tip, None)
        self.assertAlmostEqual(
            tube.mouth[2], 1.0 + math.sqrt(RADIUS**2 - 1.3**2), places=7
        )
        self.assertFalse(tube.failed)
        self.assertEqual(tube.cause, "burr")
        tube.move(0.001, (2.2, 0.0, -1.0), tip, (0.01, 0.0, 1.0), None)
        self.assertTrue(tube.failed)

    def test_stock_and_diagonal_corner_are_swept_in_three_dimensions(self):
        g = specimen(Experiment())
        roof = Roof(g, g.solid)
        limit = g.axes[0][np.flatnonzero(g.solid.any((1, 2)))[-1]] - TOP[0] + g.h / 2
        tip = (0.0, 5.0, 3.0)
        tube = Cannula(mouth=(6.0, 0.0, -1.0))
        tube.move(0.3, (-6.0, 0.0, -1.0), tip, tip, roof)
        self.assertAlmostEqual(tube.mouth[0], limit + 0.9, places=7)
        self.assertEqual(tube.cause, "stock")
        self.assertFalse(tube.failed)
        tube = Cannula(mouth=(3.0, 0.0, 1.0))
        tube.move(0.1, (3.0, 0.0, -4.0), tip, tip, roof)
        self.assertAlmostEqual(tube.mouth[2], 0.0, places=7)
        self.assertAlmostEqual(tube.contact_s, 0.08, places=7)
        skin = limit - 0.5 * g.h
        column = np.zeros_like(g.solid)
        column[
            np.argmin(abs(g.axes[0] - TOP[0] - skin)),
            np.argmin(abs(g.axes[1] - TOP[1])),
            :,
        ] = True
        roof = Roof(g, column)
        c = np.array((limit, g.h / 2, -1.0))
        a = c + (1.0, 1.0, 0.0)
        d = c + (-1.0, -1.0, 0.0)
        q = roof.hit(a, d)
        self.assertAlmostEqual(q, (1.0 - 0.9 / math.sqrt(2)) / 2, places=7)
        self.assertIsNone(roof.hit(a, c + (0.9, 0.9, 0.0)))

    def test_tangency_and_departure(self):
        tip = (0.0, 0.0, 0.0)
        self.assertIsNone(intercept((1.98, 0.0, 3.0), (4.0, 0.0, 3.0), tip, tip))
        self.assertIsNone(intercept((-2.0, 1.98, 3.0), (2.0, 1.98, 3.0), tip, tip))
        q, cause = intercept((-2.0, 1.97, 3.0), (2.0, 1.97, 3.0), tip, tip)
        self.assertEqual(cause, "shaft")
        self.assertLess(q, 0.5)


class Tail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape = irrigate(Experiment(width=0.0), capture=False)

    def test_lateral_park_occurs_only_after_physical_lift(self):
        tape = self.tape
        self.assertEqual(tape.task, ACCESS_TASK)
        rows = tape.trial.samples[tape.wash_tick :]
        xyz = rows["tip_mm"] - TOP
        self.assertGreater(xyz[abs(xyz[:, 1]) > 0.15, 2].min(), RADIUS)
        self.assertLess(xyz[-1, 1], -2.9)
        self.assertEqual(rows["removed_mm3"].sum(), 0.0)
        self.assertEqual(rows["rpm"].max(), 0.0)
        self.assertEqual(MIXED, "atlas-l4-saline/6")

    def test_inside_can_wait_for_clearance_and_return(self):
        for y in (0.0, -1.5):
            decide = controller("inside")
            obs = Observation(17.0, (0.0, y, 3.0), 0.0, 0.0, 0.4, 0.0, Suction())
            for _ in range(80):
                out = decide(obs)
                self.assertEqual(out.mouth_mm, PORTAL)
                obs = replace(
                    obs, time_s=obs.time_s + 0.1, previous=out, mouth_mm=PORTAL
                )
            obs = replace(obs, tip_mm=(0.0, y - 3.0, 3.0))
            path = []
            for _ in range(23):
                out = decide(obs)
                path.append(out.mouth_mm)
                obs = replace(
                    obs, time_s=obs.time_s + 0.1, previous=out, mouth_mm=out.mouth_mm
                )
            self.assertEqual(path[-1], PORTAL)
            self.assertGreater(path[0][2], 0.0)
            inside = [p[1] for p in path if p[2] <= -5.0]
            self.assertGreaterEqual(len(inside), 14)
            self.assertLess(min(inside), -0.1)
            self.assertGreater(max(inside), 0.1)
            if y:
                self.assertGreater(max(inside) - min(inside), 2.8)

    def test_extinction_budget_before_discharge_preserves_input_and_size(self):
        from drillbench.studio.capacity import subdivide
        from drillbench.studio.cloud import release

        raw = release(self.tape.trial)
        bound = DEFAULT_ACCESS.max_extinction_mm2
        refined = subdivide(raw, 1 / 3, max_extinction_mm2=bound)
        self.assertGreater(len(refined.time_s), len(subdivide(raw, 1 / 3).time_s))
        self.assertLessEqual(
            np.max(3 * refined.volume_mm3 / refined.diameter_mm), bound + 1.0e-12
        )
        for h in (1 / 6, 1 / 9):
            other = subdivide(raw, h, max_extinction_mm2=bound)
            np.testing.assert_array_equal(other.volume_mm3, refined.volume_mm3)
        for s in (raw, refined):
            self.assertTrue((np.diff(s.time_s) >= 0).all())
        for phase in (0, 1):

            def signature(s):
                active = s.phase == phase
                v = s.volume_mm3[active]
                return (
                    v.sum(),
                    v @ s.time_s[active],
                    v @ (1.0 / s.diameter_mm[active]),
                    v @ (s.velocity_mm_s[active] ** 2).sum(axis=1),
                )

            np.testing.assert_allclose(signature(refined), signature(raw), rtol=1.0e-10)

    def test_goal_is_not_instant_motion_or_free_teleport_on_switch_off(self):
        sim = Lavage(self.tape)
        self.assertEqual(sim.bath.resolution.engine, MIXED)
        self.assertIsNone(sim.observe().mouth_mm)
        sim.step(controller("portal")(sim.observe()))
        across = Suction((-5.6, 1.5, 3.4), True, 120.0)
        obs = sim.step(across)
        self.assertEqual(obs.previous, across)
        self.assertEqual(obs.mouth_mm, sim.bath.last.mouth)
        self.assertNotEqual(obs.mouth_mm, across.mouth_mm)
        self.assertGreater(obs.mouth_mm[0], 0.0)
        self.assertLessEqual(math.dist(PORTAL, obs.mouth_mm), 5.0)
        self.assertEqual(sim.motion.tool.contacts, 1)
        # The live servo travels into the now blocked mouth on this cut.
        self.assertTrue(sim.done)
        self.assertTrue(sim.motion.failed)
        self.assertAlmostEqual(shaft_gap(obs.mouth_mm, obs.tip_mm), 0.0, places=7)
        self.assertLessEqual(sim.motion.tool.failure_s - obs.time_s, 1.0e-6)

    def test_switching_off_does_not_teleport_the_tube(self):
        sim = Lavage(self.tape)
        first = Suction((3.0, -5.0, 3.4), True, 120.0)
        sim.step(first)
        before = sim.step(first)
        obs = sim.step(Suction())
        self.assertNotEqual(obs.mouth_mm, PORTAL)
        self.assertAlmostEqual(math.dist(before.mouth_mm, obs.mouth_mm), 5.0)
        obs = sim.step(Suction())
        self.assertFalse(sim.bath.last.suction)
        np.testing.assert_allclose(obs.mouth_mm, PORTAL, rtol=0, atol=1.0e-8)

    def test_static_controls_match_same_arm_and_fixed_boundary(self):
        for name in ("none", "portal"):
            sim = Lavage(self.tape)
            b = Bath(self.tape, resolution=DEFAULT_ACCESS)
            cmd = controller(name)(sim.observe())
            obs = sim.step(cmd)
            b.advance(obs.time_s, mouth=cmd.mouth_mm, suction=cmd.flow)
            self.assertEqual(obs.mouth_mm, cmd.mouth_mm)
            np.testing.assert_array_equal(
                sim.bath.fluid.face.numpy(), b.fluid.face.numpy()
            )
            np.testing.assert_array_equal(
                sim.bath.cloud.position.numpy(), b.cloud.position.numpy()
            )
            np.testing.assert_array_equal(sim.bath.flux_ml, b.flux_ml)
            self.assertEqual(sim.bath.packing.report(), b.packing.report())

    def test_no_flow_through_a_sealed_opening(self):
        sim = Lavage(self.tape)
        goal = Suction((3.0, 0.0, -2.0), True, 120.0)
        # Move above intact interior stock before lowering vertically.
        # A diagonal descent from the portal lands on a partially open edge.
        sim.step(Suction((3.0, 0.0, 0.7), True, 120.0))
        for _ in range(2):
            obs = sim.step(goal)
        self.assertFalse(sim.motion.failed)
        self.assertEqual(sim.motion.tool.cause, "stock")
        self.assertAlmostEqual(obs.mouth_mm[2], 0.0, places=6)
        self.assertGreater(sim.motion.occluded_s, 0.1)
        self.assertEqual(sim.bath.last.suction, 0.0)
        self.assertAlmostEqual(sim.on_s + sim.motion.occluded_s, 0.3, places=7)
        self.assertAlmostEqual(obs.aspirated_ml, sim.on_s * 2.0, places=6)

    def test_partial_opening_at_the_specimen_edge_still_aspirates(self):
        sim = Lavage(self.tape)
        obs = sim.step(Suction((3.0, 0.0, -2.0), True, 120.0))
        self.assertEqual(sim.motion.tool.cause, "stock")
        self.assertGreater(obs.mouth_mm[0], 3.9)
        self.assertEqual(sim.bath.last.suction, 120.0)
        self.assertEqual(sim.motion.occluded_s, 0.0)
        self.assertAlmostEqual(obs.aspirated_ml, 0.2, places=6)

    def test_stock_occlusion_blocks_recovery_even_in_clear_liquid(self):
        tape = self.tape
        start = tape.trial.samples["time_s"][tape.wash_tick - 1]
        trace = [
            dict(
                time_s=start + j * 0.1,
                floor_open=1.0,
                floor_transmission=1.0,
                floor_visible=0.63,
            )
            for j in range(41)
        ]
        out = _floor_summary(tape, trace, 33, start, 0.0)
        self.assertTrue(out["censored"])
        self.assertIsNone(out["recovery_s"])
        for r in trace[-4:]:
            r["floor_visible"] = 0.9
        self.assertAlmostEqual(
            _floor_summary(tape, trace, 33, start, 0.0)["recovery_s"], 3.7
        )

    def test_observed_ingress_then_inspection(self):
        run = evaluate(self.tape, controller("inside"))
        r = run.summary
        self.assertEqual(r["task"], ACCESS_TASK)
        self.assertEqual(r["engine"], MIXED)
        self.assertFalse(r["tool_collision"])
        self.assertEqual(r["contacts"], 0)
        self.assertEqual(r["end_floor_open"], 1.0)
        self.assertAlmostEqual(r["end_floor_visible"], run.trace[-1]["floor_visible"])
        self.assertGreater(r["end_floor_visible"], 0.0)
        self.assertAlmostEqual(
            r["end_floor_visible_q1"], run.trace[-1]["floor_visible_q1"]
        )
        self.assertIsNone(run.trace[0]["floor_visible_q1"])
        self.assertGreater(r["mean_transmission_q1"], r["mean_transmission"])
        for prefix in ("", "half_"):
            for row in run.trace:
                self.assertGreaterEqual(
                    row[prefix + "transmission_q1"], row[prefix + "transmission"]
                )
                if row[prefix + "floor_visible"] is not None:
                    self.assertGreaterEqual(
                        row[prefix + "floor_visible_q1"], row[prefix + "floor_visible"]
                    )
            off, clear = r["off_s"], r["cleared_s"]
            delay = recovery(
                [v["time_s"] for v in run.trace],
                [v[prefix + "floor_visible_q1"] for v in run.trace],
                clear,
            )
            self.assertEqual(r[prefix + "after_clear_s_q1"], delay)
            self.assertEqual(
                r[prefix + "recovery_s_q1"],
                None if delay is None else clear - off + delay,
            )
        self.assertLessEqual(r["max_flow_relative"], 1.0e-6)
        self.assertLessEqual(r["max_material_relative"], 1.0e-6)
        path = [x["mouth_mm"] for x in run.trace if x["mouth_mm"] is not None]
        self.assertAlmostEqual(min(x[2] for x in path), -5.0)
        self.assertAlmostEqual(math.dist(path[-1], PORTAL), 0.0)
        self.assertLessEqual(
            max(math.dist(a, b) for a, b in zip(path, path[1:])), 5.000001
        )
        for sample in run.trace[-40:]:
            self.assertGreaterEqual(sample["floor_haze"], 0.0)
            self.assertGreaterEqual(sample["floor_cover"], 0.0)
            self.assertLessEqual(
                sample["floor_visible"], sample["floor_transmission"] + 1e-6
            )
            self.assertIsNotNone(sample["half_floor_visible"])

    def test_approaching_real_arm_finishes_with_tool_failure(self):
        tape = irrigate(Experiment(width=3.0), capture=False)
        run = evaluate(tape, lambda obs: Suction((0.0, 0.65, 3.4), True, 120.0))
        r = run.summary
        self.assertTrue(r["tool_collision"])
        self.assertEqual(r["failure"], "tool_collision")
        self.assertEqual(r["last_contact"], "shaft")
        self.assertEqual(r["contacts"], 1)
        self.assertAlmostEqual(r["failure_s"], 0.84118, places=4)
        self.assertLessEqual(r["time_s"], r["failure_s"])
        self.assertIsNone(r["through_s"])
        self.assertIsNone(r["wash_start_s"])
        self.assertIsNone(r["recovery_s"])
        self.assertTrue(run.trace[-1]["failed"])
        for key in ("recovery_s_q1", "after_clear_s_q1", "half_recovery_s_q1"):
            self.assertIsNone(r[key])
        self.assertTrue(r["censored_q1"])

    def test_half_diagnostic_has_a_distinct_seed_per_clock_shared_by_pairs(self):
        from drillbench.studio.visibility import SEED

        def seed(k, dt):
            opts = replace(DEFAULT_ACCESS, step_s=dt, coupling_s=dt, offset_s=k * dt)
            return Lavage(self.tape, resolution=opts, device="cpu").half_seed

        self.assertEqual(seed(0, 0.001), SEED)
        self.assertEqual(seed(3, 0.001), SEED + 3)
        self.assertEqual(seed(3, 0.0005), SEED + 3)
        self.assertEqual(seed(0.5, 0.001), SEED + 10)
        self.assertEqual(seed(9.5, 0.001), SEED + 19)


class PacketBudget(unittest.TestCase):
    def test_double_quadrature_only_if_both_paths_fit_the_cost_limit(self):
        from scripts.research.optical_sampling import selection, COARSE, FINE

        rows = [
            dict(phase_ms=k, path=name, max_extinction_mm2=cap, elapsed_s=sec)
            for name in ("narrow", "sweep")
            for k in (0, 3)
            for cap, sec in ((COARSE, 10.0), (FINE, 13.0))
        ]
        self.assertEqual(selection(rows)["selected_mm2"], 0.0086)
        rows[-1]["elapsed_s"] += 0.01
        self.assertEqual(selection(rows)["selected_mm2"], 0.0172)
        with self.assertRaises(ValueError):
            selection(rows[:-1])

    def test_two_sd_control_uses_both_arms_and_never_silently_drops_a_phase(self):
        from scripts.research.packet_control import compare

        a = [0.21, 0.23] * 5
        self.assertTrue(compare(a, [0.23] * 10)["within"])
        self.assertFalse(compare(a, [0.25] * 10)["within"])
        with self.assertRaises(ValueError):
            compare(a, [0.25] * 9)
        with self.assertRaises(ValueError):
            compare([0] * 7, [0] * 7)
