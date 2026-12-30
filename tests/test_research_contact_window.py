"""The compliant task keeps images observable and contact truth private."""

from unittest import TestCase

import numpy as np


class Symptoms(TestCase):
    def test_implicit_reaction_and_contact_are_counted_after_release(self):
        from drillbench.studio.contact_window import events
        from drillbench.studio.flex_drive import Response
        from dataclasses import replace

        s = Response(
            time_s=0.002,
            dt_s=0.002,
            rpm=0.0,
            burr_n=(0.0, 0.0, 0.0),
            lip_n=(0.0, 0.0, 0.0),
            lift_n=0.0,
            balance_n=0.0,
            tissue_balance_n=0.0,
            work_error_n_mm=0.0,
            external_n_mm=0.0,
            overlap_mm=0.0,
            peak_mm=0.0,
            min_j=1.0,
            iterations=1,
            burr_mm2=0.0,
            lip_mm2=0.0,
        )
        spot = replace(
            s, burr_n=(0.0, 0.0, 0.001), burr_mm2=0.3, rpm=80000.0, time_s=0.004
        )
        tip = replace(
            s, time_s=0.006, lip_mm2=0.02, lip_n=(0.0, 0.0, 0.003), lift_n=0.002
        )
        a = events([s, spot, tip, replace(s, time_s=0.008)], 0.008)
        self.assertAlmostEqual(a["first_s"], 0.004)
        self.assertAlmostEqual(a["turning_s"], 0.002)
        self.assertAlmostEqual(a["contact_s"], 0.004)
        self.assertAlmostEqual(a["max_burr_n"], 0.001)
        self.assertAlmostEqual(a["max_lip_n"], 0.003)
        self.assertFalse(events([s, spot], 0.003)["touched"])
        pull = replace(s, lift_n=0.01)
        pair = replace(spot, lip_mm2=0.2)
        self.assertFalse(events([pull], 0.004)["touched"])
        simultaneous = events([pull, pair], 0.004)
        self.assertEqual(simultaneous["contact_s"], 0.002)
        self.assertEqual(simultaneous["max_lift_n"], 0.01)
        self.assertEqual(simultaneous["burr_s"], simultaneous["lip_s"])

    def test_experiment_preserves_observation_and_does_not_reveal_lower_tissue(self):
        from drillbench.studio.contact_window import WindowTask, TASK, ENGINE
        from drillbench.studio.laminotomy import Case, Command, Report, TASK as FIXED

        a = WindowTask(Case(seed=90), packets=8192)
        b = WindowTask(Case(seed=90, below="dura"), packets=8192, scope=a._eye.scope)
        self.assertNotEqual(TASK, FIXED)
        ta, tb = a.observe(), b.observe()
        np.testing.assert_array_equal(ta.arm, tb.arm)
        self.assertFalse(hasattr(ta, "tissue"))
        self.assertFalse(hasattr(ta, "window"))
        np.testing.assert_array_equal(ta.image, tb.image)
        self.assertFalse(ta.image.flags.writeable)
        a.step(Command())
        self.assertAlmostEqual(a.observe().time_s, 0.1)
        self.assertFalse(a.trace[-1]["deformation"]["touched"])
        a.step(Report("handoff"))
        result = a.result()
        self.assertEqual(result["task"], TASK)
        self.assertEqual(result["engine"], ENGINE)
        self.assertEqual(result["verdict"], "unneeded_handoff")
        self.assertFalse(result["tissue"]["touched"])

    def test_actual_upper_shape_changes_the_same_camera_and_contact_precludes_success(
        self,
    ):
        from drillbench.studio.contact_window import WindowTask
        from drillbench.studio.laminotomy import Case, Command, Motion, Report
        from drillbench.studio.lamina import RADIUS, TOP
        from drillbench.studio.actuation import Robot
        from drillbench.studio.servo import Drive

        class Open(WindowTask):
            def _machine(self, case):
                m = super()._machine(case)
                w = m.world
                g = w.grid
                x, y = [a - c for a, c in zip(g.axes[:2], TOP[:2], strict=True)]
                hole = x[:, None] ** 2 + y[None, :] ** 2 < 2.35**2
                g.solid[hole] = False
                g.field[hole] = 0.0  # remove bone from the rendered specimen too
                w.columns[hole] = False
                m.openings.unsealed[hole] = 0
                start = TOP + np.array([0.08, 0.12, RADIUS - 6.59])
                w.drive = Drive(g, start, robot=Robot(start), axis=(0.0, 0.0, -1.0))
                w.drive.rpm = w.drive.set_rpm = 0.0
                m.start = start
                return m

        e = Open(Case(below="dura"), packets=1024)
        o = e.step(Command(Motion((0.08, 0.12, RADIUS - 6.93), 4.0, 0.0)))
        self.assertFalse(e.done)
        self.assertTrue(e.trace[-1]["deformation"]["touched"])
        actual = o.image.copy()
        w = e.window
        soft = e._eye.soft
        np.testing.assert_allclose(soft[-1][0] - TOP, w.body.x, atol=1.0e-12)
        e._eye.soft = w.parts(points=w.body.rest)
        self.assertGreater(np.count_nonzero(np.any(e._eye() != actual, axis=2)), 0)
        e._eye.soft = soft
        r = e.result(Report("handoff", "dura"))
        self.assertTrue(r["tissue"]["touched"])
        self.assertTrue(r["harm"])
        self.assertFalse(r["success"])
        self.assertGreater(r["tissue"]["max_burr_n"], 0.0)
        self.assertGreater(r["tissue"]["peak_changed_cells"], 0)
        self.assertEqual(r["verdict"], "tissue_contact")
