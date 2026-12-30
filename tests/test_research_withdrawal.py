"""A clear liquid with a parked burr is not a view of the laminar floor."""

from functools import partial
import unittest

import numpy as np

from drillbench.studio.lamina import Experiment, RADIUS, TOP
from drillbench.studio.lavage import evaluate, policy
from drillbench.studio.wet import wash, WASH_TASK


class Pullback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = Experiment(width=0.0, increment=1.0)
        cls.trials = [wash(case, withdraw=x, h=0.5) for x in (False, True)]

    def test_servo_unpowered_and_does_not_recross_the_rim(self):
        a, b = self.trials
        self.assertEqual(a.wash_tick, b.wash_tick)
        k = a.wash_tick
        first, second = a.trial.samples, b.trial.samples
        np.testing.assert_array_equal(first[:k], second[:k])
        for tape in self.trials:
            self.assertEqual(tape.task, WASH_TASK)
            s = tape.trial.samples
            self.assertEqual(s[k - 1]["phase"], "stop")
            self.assertAlmostEqual(s["time_s"][-1] - s["time_s"][k - 1], 4.0)
            self.assertEqual(s["set_rpm"][k:].max(), 0.0)
            self.assertEqual(s["rpm"][k:].max(), 0.0)
            self.assertEqual(s["removed_mm3"][k:].sum(), 0.0)
            self.assertLess(s["overlap_mm"][k:].max(), 0.10)
            self.assertLess(s["force_residual_n"][k:].max(), 1.0e-5)
            self.assertEqual(len(tape.ends), len(s))
            self.assertEqual(len(tape.trial.frames), 105)
            for f in tape.trial.frames[-40:]:
                np.testing.assert_array_equal(tape.solid(f.tick), f.field >= 0.5)
        self.assertLess(first["tip_mm"][k:, 2].max() - TOP[2], 0.0)
        self.assertGreater(second["tip_mm"][-1, 2] - TOP[2], RADIUS + 1)
        self.assertLess(np.max(np.abs(np.diff(second["tip_mm"][k:, 2]))), 0.02)
        self.assertGreater(
            np.linalg.norm(b.trial.frames[-1].joints - b.trial.frames[-41].joints),
            0.001,
        )
        self.assertEqual(second["phase"][k], "withdraw")
        self.assertEqual(second["phase"][-1], "wash")

    def test_matched_wash_window_at_identical_inflow(self):
        held, lifted = [evaluate(t, partial(policy, "none")) for t in self.trials]
        for run in (held, lifted):
            r = run.summary
            self.assertEqual(r["task"], WASH_TASK)
            self.assertEqual(len(run.trace), 105)
            self.assertAlmostEqual(r["time_s"], 10.4)
            self.assertAlmostEqual(r["wash_start_s"], 6.4)
            self.assertAlmostEqual(r["water_ml"]["inlet"], 10.4 * 170 / 60, places=4)
            self.assertIsNone(run.trace[0]["floor_transmission"])
            self.assertAlmostEqual(
                r["marrow_mm3"]["released"],
                run.tape.trial.summary["marrow_mm3"]
                + run.tape.trial.summary["pore_mm3"],
            )
            self.assertGreater(r["floor_rays"], 0)
            for row in run.trace[-40:]:
                self.assertLessEqual(row["floor_transmission"], row["floor_open"])
                self.assertLessEqual(row["floor_open"], 1.0)
        n = held.source.end(held.summary["wash_start_s"])
        self.assertEqual(lifted.source.end(lifted.summary["wash_start_s"]), n)
        for field in (
            "time_s",
            "position_mm",
            "velocity_mm_s",
            "diameter_mm",
            "volume_mm3",
            "phase",
            "density",
        ):
            np.testing.assert_array_equal(
                getattr(held.source, field)[:n], getattr(lifted.source, field)[:n]
            )
        self.assertEqual(held.summary["floor_rays"], lifted.summary["floor_rays"])
        self.assertIsNone(held.summary["cleared_s"])
        self.assertTrue(held.summary["censored"])
        self.assertLess(held.summary["end_floor_open"], 0.5)
        self.assertGreater(lifted.summary["cleared_s"], 7.5)
        self.assertLess(lifted.summary["cleared_s"], 7.8)
        self.assertEqual(lifted.summary["end_floor_open"], 1.0)
        if not lifted.summary["censored"]:
            delay = lifted.summary["cleared_s"] - lifted.summary["off_s"]
            self.assertGreaterEqual(lifted.summary["recovery_s"], delay)
            self.assertAlmostEqual(
                lifted.summary["after_clear_s"], lifted.summary["recovery_s"] - delay
            )
        for left, right in zip(held.trace[:65], lifted.trace[:65]):
            self.assertEqual(left["transmission"], right["transmission"])
            self.assertEqual(left["water_ml"], right["water_ml"])


class FloorTests(unittest.TestCase):
    def test_only_unblocked_rays_to_original_floor_count(self):
        from drillbench.studio.turbidity import ROI, floor_view

        ref = np.full(ROI.shape, -1.0)
        ref[72, 70:75] = (0, 1, 5, 5, 5)
        ref[0, 0] = 5.0
        tau = np.zeros((*ROI.shape, 2))
        self.assertEqual(floor_view(ref, ref, tau, 4.78), (3, 1, 1))
        cur = ref.copy()
        cur[72, 72] = -1.0
        cur[72, 73] = 3
        tau[72, 74] = np.log(2)
        n, geom, actual = floor_view(ref, cur, tau, 4.78)
        self.assertEqual(n, 3)
        self.assertEqual(geom, 1 / 3)
        self.assertAlmostEqual(actual, 1 / 12)
        self.assertEqual(floor_view(ref, ref, tau, 6.0), (0, None, None))

    def test_flat_floor_matches_pinhole_intersections_before_and_after_occlusion(self):
        from drillbench.studio.current import Fluid, Boundary
        from drillbench.studio.cloud import Source
        from drillbench.studio.particles import Particles
        from drillbench.studio.turbidity import CAM, K, SIZE, FOCAL, WIDTH, ROI, Meter

        water = Fluid()
        b = water.box
        particles = Particles(
            water,
            Source(
                np.zeros(1),
                np.zeros((1, 3)),
                np.zeros((1, 3)),
                np.array([0.015]),
                np.array([2000.0]),
                np.array([0.001]),
                np.zeros(1, dtype=int),
            ),
        )
        meter = Meter(particles)
        stock = np.broadcast_to(b.xyz[2] < -5.0, b.shape)
        y, x = np.nonzero(ROI)
        xy = np.column_stack((x, y)) + (1.0 - WIDTH) / 2
        k = 1.0 + 4.0 * K * (xy**2).sum(axis=1) / WIDTH**2
        rays = CAM.axes[2] + (xy @ CAM.axes[:2]) * (k * SIZE / (FOCAL * WIDTH))[:, None]
        eye = CAM.origin - TOP
        surface = eye - rays * ((5 + eye[2]) / rays[:, 2])[:, None]
        reference = int(np.all(abs(surface) < -b.lower, axis=1).sum())
        for tip in ((20.0, 20.0, 20.0), (0.0, 0.0, 1.65), (20.0, 20.0, 20.0)):
            water._boundary(stock, Boundary(tip=tip, irrigation=0.0), water.star)
            count, exposed, visible = meter.floor(meter.observe(), 4.78)
            self.assertEqual(count, reference)
            self.assertEqual(exposed, visible)
            if tip[0]:
                self.assertEqual(exposed, 1.0)
            else:
                self.assertLess(exposed, 1.0)

    def test_no_floor_or_no_exit_cannot_be_a_recovery(self):
        from drillbench.studio.lavage import _floor_summary
        from types import SimpleNamespace

        s = np.zeros(12, dtype=[("time_s", float), ("tip_mm", float, (3,))])
        times = np.arange(12) / 10.0
        s["time_s"] = times
        s["tip_mm"][:, 2] = TOP[2] + RADIUS + 1
        s["tip_mm"][[0, 1, 4], 2] -= 2
        t = SimpleNamespace(
            wash_tick=1, withdraw=True, trial=SimpleNamespace(samples=s)
        )
        trace = [dict(time_s=x, floor_open=1.0, floor_transmission=1.0) for x in times]
        r = _floor_summary(t, trace, 1, 0.0, 0.0)
        self.assertEqual(r["optical_recovery_s"], 0.0)
        self.assertEqual(r["recovery_s"], 0.5)
        self.assertEqual(r["after_clear_s"], 0.0)
        self.assertTrue(_floor_summary(t, trace, 0, 0.0, 0.0)["censored"])
        s["tip_mm"][-1, 2] -= 2
        self.assertTrue(_floor_summary(t, trace, 1, 0.0, 0.0)["censored"])


class MovingBed(unittest.TestCase):
    def test_reused_wall_snapshot_cannot_hold_a_deposit_on_a_lifting_burr(self):
        from drillbench.studio.current import Fluid, Boundary, BURR, FREE
        from drillbench.studio.cloud import Source, DEPOSITED, SUSPENDED
        from drillbench.studio.particles import Particles

        water = Fluid()
        water.update(
            np.zeros(water.box.shape, bool),
            Boundary(irrigation=0.0, tip=(0.0, 0.0, 1.65)),
        )
        kind = water.kind.numpy()
        i, j, k = np.argwhere((kind == FREE) & (np.roll(kind, 1, axis=2) == BURR))[0]
        x = water.box.lower + (np.array([i, j, k]) - 0.5) * water.box.pitch
        material = Source(
            np.zeros(1),
            x[None],
            np.zeros((1, 3)),
            np.array([0.015]),
            np.array([2000.0]),
            np.array([0.0001]),
            np.zeros(1, dtype=int),
        )
        cloud = Particles(water, material)
        cloud.status.assign(np.array([DEPOSITED], np.int32))
        cloud.advance(0.0, 0.001, 0.001)
        self.assertEqual(int(cloud.status.numpy()[0]), DEPOSITED)
        cloud.advance(0.001, 0.002, 0.001, moving=True)
        self.assertEqual(int(cloud.status.numpy()[0]), SUSPENDED)
