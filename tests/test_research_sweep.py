"""One physical run is the source of the mill telemetry, geometry and emissions."""

from dataclasses import replace
import math
import unittest
import numpy as np

from drillbench.studio.cut import ENGINE, TASK, Layer, Mechanism, PHASE_INTERFACE
from drillbench.studio.lamina import Experiment, TOP
from drillbench.studio.sweep import Action, Sweep, simulate


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = simulate(Experiment())

    def test_complete(self):
        r = self.run_data
        a = r.samples
        s = r.summary
        self.assertEqual(
            (s["engine"], s["task"], s["emissions"]), (ENGINE, TASK, PHASE_INTERFACE)
        )
        self.assertEqual(s["tool"]["burr"], "fluted")
        self.assertTrue(s["complete"])
        self.assertGreater(s["elapsed_s"], 1.0)
        self.assertGreater(s["wall_s"], 0.0)
        self.assertGreater(s["through_s"], 0.0)
        self.assertGreater(s["jump_mm"], 0.0)
        self.assertLess(s["through_s"], s["elapsed_s"])
        self.assertGreater(s["cuts"], 0)
        self.assertGreater(s["passes"], 1)
        self.assertGreater(s["mineral_mm3"], 0.0)
        self.assertGreater(s["marrow_mm3"], 0.0)
        self.assertLess(s["max_overlap_mm"], 0.1)
        self.assertGreater(a["rpm"].max(), 59000.0)
        self.assertEqual(a["rpm"][-1], 0.0)
        self.assertTrue(np.all(a["torque_nm"] <= 0.03 + 1e-10))
        self.assertTrue(np.all(a["power_w"] <= 90.0 + 1e-8))
        np.testing.assert_allclose(
            a["rpm"] * math.tau / 60.0 * a["torque_nm"], a["power_w"], atol=1e-11
        )
        self.assertGreater(a["local_bite_um"].max(), 0.0)
        self.assertGreater(a["feed_mm_s"].max(), 0.0)
        self.assertLess(s["volume_error_mm3"], 1e-9)
        self.assertLess(s["work_error_j"], 1e-9)
        self.assertGreater(s["layers_mm3"]["cortex"], 0.0)
        self.assertGreater(s["layers_mm3"]["trabecular"], 0.0)
        self.assertGreater(s["layers_mm3"]["transition"], 0.0)
        self.assertGreater(s["modes_mm3"]["strut"], 0.0)
        self.assertGreater(s["modes_mm3"]["plate"], 0.0)

    def test_phase_offsets_cover_every_particle(self):
        r = self.run_data
        p = r.parcels
        self.assertIn(Mechanism.PLATE, p["mode"])
        self.assertIn(Layer.TRABECULAR, p["layer"])
        self.assertEqual(r.samples["parcel_end"][-1], len(p))
        self.assertEqual(r.samples["marrow_end"][-1], len(r.marrow))
        self.assertGreater(np.linalg.norm(p["velocity_mm_s"], axis=1).max(), 100.0)
        self.assertTrue(np.all(p["diameter_mm"] > 0.0))
        self.assertTrue(np.all(np.abs(p["position_mm"] - TOP) < 7.0))
        totals = np.r_[0.0, np.cumsum(p["volume_mm3"])][r.samples["parcel_end"]]
        fluid = np.r_[0.0, np.cumsum(r.marrow["volume_mm3"])][r.samples["marrow_end"]]
        np.testing.assert_allclose(
            totals + fluid, np.cumsum(r.samples["removed_mm3"]), rtol=1e-11, atol=1e-10
        )

    def test_robot_frames_correspond_to_actually_cut_geometry(self):
        r = self.run_data
        self.assertGreater(len(r.frames), 10)
        self.assertEqual(r.frames[0].tick, 0)
        self.assertEqual(r.frames[-1].tick, len(r.samples))
        self.assertTrue(np.any(r.frames[-1].field != r.frames[0].field))
        self.assertEqual(r.frames[-1].pose.shape, (8, 7))
        from scipy.spatial.transform import Rotation

        for f in r.frames[1::8]:
            wrist = f.pose[-1]
            measured = wrist[:3] + Rotation.from_quat(wrist[3:]).apply([0, 0, 215])
            np.testing.assert_allclose(
                measured, r.samples["tip_mm"][f.tick - 1], atol=5.0e-5
            )

    def test_measurement_only_policy_and_overload(self):
        v = Sweep(Experiment(rpm=0.0, feed=7.0))
        for _ in range(130):
            s = v.step(Action((0.0, 0.0, -7.0), 0.0))
        self.assertEqual(v.grid.total_mm3, 0.0)
        self.assertTrue(s.sample.alarm)
        self.assertLess(s.factor, 1.0)
        self.assertLess(s.sample.overlap_mm, 0.1)
        o = v.observe()
        self.assertEqual(o["tool"]["burr"], "fluted")
        for word in (
            "force_law",
            "normal_ratio",
            "fraction",
            "plane",
            "planned_plane",
            "bound_mm",
        ):
            self.assertNotIn(word, o)

    def test_local_package_has_no_pickle_and_keeps_sampling_boundary(self):
        from io import BytesIO
        import json
        from drillbench.studio.sweep import archive

        r = self.run_data
        with np.load(BytesIO(archive(r)), allow_pickle=False) as a:
            for k in a.files:
                self.assertFalse(a[k].dtype.hasobject)
            self.assertEqual(json.loads(str(a["summary"]))["task"], TASK)
            np.testing.assert_array_equal(a["parcels"], r.parcels)
            np.testing.assert_array_equal(a["samples"], r.samples)
            self.assertAlmostEqual(a["samples"]["dt_s"].sum(), r.summary["elapsed_s"])
            self.assertEqual(a["frame_tick"][-1], len(r.samples))
            self.assertEqual(a["frame_field"].shape[1:], r.world.grid.shape)

    def test_retry_a_failed_trial_preserves_material_and_clock(self):
        from unittest.mock import patch
        from drillbench.studio.servo import BalanceFailure

        w = Sweep()
        original = w.drive._solve

        def exercise(dt, *args):
            if dt > 0.001:
                raise BalanceFailure("exercise the pre-commit retry")
            return original(dt, *args)

        with patch.object(w.drive, "_solve", side_effect=exercise):
            steps = list(w.intervals(Action((0.0, 0.0, -1.0), 80000)))
        self.assertEqual(len(steps), 2)
        self.assertEqual(w.grid.elapsed, 0.002)
        self.assertEqual(w.grid.index, 2)
        self.assertAlmostEqual(
            sum(t.sample.cut.removed_mm3 for t in steps), w.grid.total_mm3
        )

    def test_input_guard(self):
        for velocity, rpm in [
            ((0, 0, 0), -1),
            ((math.nan, 2, 3), 5),
            ((1.0, 2.0), 8),
            ((100.0, 0.0, 0.0), 100.0),
        ]:
            with self.assertRaises(ValueError):
                Action(velocity, rpm)
        with self.assertRaises(ValueError):
            simulate(replace(Experiment(), increment=0.0))
