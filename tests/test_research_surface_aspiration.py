"""Dynamic coupling of a deformable lip, local pressure and tube flow."""

from unittest import TestCase
import numpy as np


class Dynamics(TestCase):
    def test_same_central_spring_under_alternating_loads_and_variable_dt(self):
        from drillbench.studio.surface_aspiration import Motion
        from drillbench.studio.spring_mode import calibrated

        m = Motion("nerve")
        previous = calibrated("nerve").start()
        for i in range(60):
            applied = 0.00025 if i < 15 else -0.0004 if i < 35 else 0.0
            dt = (0.00025, 0.00025, 0.000125)[i % 3]
            x = previous.step(dt, lambda _: applied)
            sol = m.step(applied * m.surface.dual, 0.7, dt)
            self.assertLess(sol.residual_n, 1e-10)
            self.assertEqual(sol.normal_mn, 0.0)
            np.testing.assert_allclose(sol.y, m.surface.axis * x, atol=1e-10)
            np.testing.assert_allclose(
                m.surface.spring.memory, previous.memory, atol=1e-11
            )
            self.assertAlmostEqual(m.surface.spring.x, x, places=10)
            self.assertAlmostEqual(
                m.surface.spring.velocity, previous.velocity, delta=1e-7
            )

    def test_zero_work_relaxation_of_an_independent_shape_mode(self):
        from drillbench.studio.surface_aspiration import Motion

        m = Motion("dura")
        s = m.surface
        z = np.sin(np.arange(len(s.nodes))) * 0.005
        m.y = z - (z @ s.dual) * s.axis
        e0 = m.y @ s.shape @ m.y / 2
        e = e0
        for _ in range(60):
            b = m.step(np.zeros_like(m.y), 0.4, 0.000125)
            self.assertAlmostEqual(s.dual @ b.y, 0.0, places=10)
            self.assertEqual(b.normal_mn, 0.0)
            after = (m.v @ s.mass @ m.v + b.y @ s.shape @ b.y) / 2
            self.assertLessEqual(after, e + 1.0e-13)
            e = after
        self.assertLess(e, 0.001 * e0)

    def test_flow_depends_on_computed_shape_and_release_unloads_the_lip(self):
        from drillbench.studio.surface_aspiration import SurfaceChamber, Command

        env = SurfaceChamber("dura", initial_mm=0.05)
        before = env.opening()
        normal = False
        for _ in range(80):
            prev = env.opening()
            r = env.step(Command(0.05, -80.0))
            self.assertAlmostEqual(r.flow.open_fraction, prev)
            self.assertGreaterEqual(r.gap_mm, -1e-9)
            self.assertLessEqual(r.gap_mm * r.normal_mn, 1e-8)
            self.assertGreaterEqual(r.normal_mn, 0)
            self.assertLess(abs(r.flow.residual), 1e-7)
            normal |= r.contact
        self.assertTrue(normal)
        self.assertLess(env.opening(), before)
        self.assertGreater(env.contact_s, 0)
        for _ in range(160):
            r = env.step(Command(0.45, None))
        self.assertFalse(r.contact)
        self.assertEqual(env.opening(), 1.0)
        self.assertAlmostEqual(r.offset_mm, 0.45, places=9)

    def test_dry_lumen_and_command_slew(self):
        from drillbench.studio.surface_aspiration import SurfaceChamber, Command

        env = SurfaceChamber("nerve", initial_mm=0.5, height_cm=0.0)
        r = env.step(Command(0.1, -40.0))
        self.assertEqual(r.time_s, 0.0)
        self.assertTrue(env.air)
        self.assertEqual(r.offset_mm, 0.5)
        self.assertRaises(ValueError, env.step, Command(0.5, None))
        env = SurfaceChamber("nerve", initial_mm=0.5)
        for dt in (0.0, -0.00025, 0.02, np.nan):
            self.assertRaises(ValueError, env.step, Command(0.1, None), dt)
        for i in range(5):
            r = env.step(Command(0.1, None), 0.001)
            self.assertAlmostEqual(r.offset_mm, 0.5 - 0.05 * (i + 1))
            self.assertFalse(r.contact)

    def test_both_incumbent_and_surface_study_share_the_rigid_control(self):
        from scripts.research.aspiration_study import Case, run, check
        from drillbench.studio.surface_aspiration import TASK, ENGINE

        self.assertEqual(TASK, "l4-aspiration/2")
        self.assertEqual(ENGINE, "atlas-l4-aspiration/2")
        c = Case("ligament", 0.15, -40.0)
        old = run(c, duration=0.02, release=0.015)
        revised = run(c, duration=0.02, release=0.015, surface=True)
        self.assertAlmostEqual(
            old["fixed_suction_ml"], revised["fixed_suction_ml"], places=12
        )
        self.assertIn("nodal_peak_mm", revised)
        self.assertNotIn("nodal_peak_mm", old)
        self.assertLess(revised["max_complement_n_mm"], 1e-10)
        self.assertGreater(revised["nodal_peak_mm"], c.clearance_mm)
        self.assertLess(revised["water_error_ml"], 1.0e-9)
        self.assertRaises(ValueError, check, old, c, surface=True)
        self.assertRaises(ValueError, check, revised, c, surface=False)

    def test_archived_runs_match_all_commands_and_rigid_controls(self):
        from dataclasses import asdict
        from pathlib import Path
        import json
        from scripts.research.aspiration_study import design, check
        from drillbench.studio.surface_aspiration import TASK, ENGINE

        base = Path(__file__).resolve().parents[1] / "benchmarks"
        legacy = json.loads((base / "aspiration.json").read_text())
        report = json.loads((base / "surface-aspiration.json").read_text())
        self.assertEqual((report["task"], report["engine"]), (TASK, ENGINE))
        self.assertEqual(report["hold_s"], legacy["hold_s"])
        self.assertEqual(report["release_s"], legacy["release_s"])
        for c, x, y in zip(design(), legacy["cases"], report["cases"], strict=True):
            check(y, c, surface=True)
            self.assertEqual(y["case"], asdict(c))
            self.assertAlmostEqual(x["opening_start"], y["opening_start"], places=12)
            self.assertAlmostEqual(
                x["fixed_suction_ml"], y["fixed_suction_ml"], places=12
            )
            self.assertLessEqual(y["max_complement_n_mm"], 1e-10)
            if c.vacuum_mmhg is None or c.clearance_mm == 0.35:
                self.assertAlmostEqual(y["nodal_peak_mm"], 0.0, places=10)
                self.assertAlmostEqual(
                    y["hold_suction_ml"], y["fixed_suction_ml"], places=10
                )
