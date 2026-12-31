"""Read only the simulated robot sensors, on the same runs as breath.json."""

import unittest

import numpy as np


class Capture(unittest.TestCase):
    def test_hold_out_both_extremes_and_all_their_phases(self):
        from scripts.research.breakthrough_trace import selected

        dev, test = (selected(s) for s in ("develop", "evaluate"))
        self.assertEqual({j.case for j in dev}, {"p05.2", "p08.2"})
        self.assertEqual({j.case for j in test}, {"p01.2", "p03.2"})
        self.assertEqual(len(set(dev + test)), 300)
        self.assertEqual((len(dev), len(test)), (150, 150))
        with self.assertRaises(ValueError):
            selected("both")

    def test_marker_velocity_cannot_see_unreceived_or_future_positions(self):
        from scripts.research.breakthrough_trace import velocity

        # A 3 mm/s ramp, ten samples starting at t=0. The tenth is
        # acquired at 300 ms and arrives at exactly 400 ms.
        x = np.arange(22) / 10
        v = velocity(x, 355)
        self.assertEqual(v.shape, (355,))
        np.testing.assert_array_equal(v[:199], 0)
        np.testing.assert_allclose(v[199:], 3.0, atol=1.0e-12)
        x[12:] += 100.0
        changed = velocity(x, 355)
        np.testing.assert_array_equal(changed[:249], v[:249])
        self.assertGreater(changed[249], 3.0)

    def test_optical_noise_is_reproducible_and_independent_of_the_tail(self):
        from scripts.research.breakthrough_trace import exposures

        t = np.arange(1, 60001) * 0.002
        a = exposures(t, t * 3, seed=11)
        b = exposures(t[:500], t[:500] * 3, seed=11)
        np.testing.assert_array_equal(b, a[:31])
        error = a - np.arange(3601) / 10
        self.assertLess(abs(error.mean()), 0.003)
        self.assertAlmostEqual(error.std(), 0.05, delta=0.002)
        self.assertFalse(np.array_equal(a, exposures(t, t * 3, seed=12)))

    def test_recorded_rows_are_the_actual_noisy_encoder_and_wrist_samples(self):
        from scripts.research.breath_study import Job, ArmRun
        from scripts.research.breakthrough_trace import Recording
        from drillbench.studio.live import Motion
        from drillbench.studio.laminotomy import PLAN

        j = Job("p05.2", 1.1, 3, 5.0)
        reference, new = ArmRun(j), Recording(j)
        start = (*PLAN.line_mm[0], PLAN.radius_mm + 0.2)
        expected = []
        for _ in range(5):
            motion = Motion(start, 5.0, PLAN.rpm)
            arm = reference.step(motion).arm
            new.step(motion)
            expected.append(arm[:, [0, 1, 2, 3, 4, 5, 7]])
        snapshot = new.capture()
        self.assertEqual(snapshot["arm"].shape, (250, 7))
        np.testing.assert_array_equal(snapshot["arm"], np.vstack(expected))
        self.assertEqual(len(snapshot["depth_mm"]), 250)
        self.assertLess(snapshot["depth_mm"].max(), -5)
        self.assertGreater(snapshot["arm"][:, 6].max(), 0.0)
        self.assertGreater(snapshot["arm"][:10, 3].std(), 0.01)
        self.assertEqual(len(snapshot["marker_mm"]), 16)

    def test_baseline_rejects_changed_geometry_and_decision(self):
        from scripts.research.breakthrough_trace import check_against

        a = dict(
            outcome="opened",
            time_s=20.0,
            first_s=17.2,
            opened_mm2=0.1,
            deepest_mm=0.5,
            first_dura_s=None,
            first_ligament_s=None,
        )
        check_against(dict(a, deepest_mm=0.5000000001), a)
        for k, v in dict(
            outcome="handoff",
            first_s=17.202,
            opened_mm2=0.0,
            time_s=21.0,
            deepest_mm=0.51,
            first_dura_s=20.0,
        ).items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_against({**a, k: v}, a)
