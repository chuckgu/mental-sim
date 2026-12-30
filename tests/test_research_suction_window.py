"""A solid-clipped suction mouth on the pressure grid, including signed fluxes."""

from unittest import TestCase
import numpy as np


def aperture():
    from drillbench.studio.window import Access
    from drillbench.studio.current import Chamber

    box = Chamber()
    x, y, z = box.xyz
    bone = (
        (x * x + np.maximum(0.0, np.abs(y) - 1.7) ** 2 > 1.9**2)
        & (np.abs(z + 3.0) < 3.0)
        & (np.abs(x) < 6.0)
        & (np.abs(y) < 6.0)
    )
    return Access(box, bone, {})


class Exchange(TestCase):
    def test_suction_survives_a_subcell_gap_but_respects_the_sealed_limit(self):
        from drillbench.studio.suction_window import LipFlow
        from drillbench.studio.current import Chamber, FREE, TUBE
        from drillbench.studio.hydraulics import Supply

        box = Chamber()
        x, y, z = box.xyz
        stock = np.broadcast_to(z < 0.0, box.shape).copy()
        f = LipFlow(box)
        for fraction in (0.35, 0.5, 0.0, 1.0):
            if fraction == 0.5:
                gates = np.array([1.0 if i < 32 else 0.0 for i in range(64)])
            else:
                gates = np.full(64, fraction)
            f.connect(stock, 0.02, gates)
            self.assertEqual(f.direct_faces, 0)
            flow = f.drive(Supply(vacuum_mmhg=-20.0), dt=0.00025)
            self.assertAlmostEqual(flow.open_fraction, fraction)
            self.assertEqual(flow.suction > 0.0, fraction > 0.0)
            meter = f.check()
            self.assertEqual(meter.wall_leak, 0.0)
            self.assertLess(meter.relative, 1e-6)
            self.assertAlmostEqual(meter.suction, flow.suction, delta=1e-4)
            k = f.kind.numpy()
            u = f.face.numpy()
            q = f.map.index
            actual = u[tuple(q.T)] * f.map.sign * box.pitch**2 * 0.06
            np.testing.assert_allclose(
                actual, f.map.weights(gates) * flow.suction, atol=1e-5
            )
            self.assertGreaterEqual(actual.min(), 0.0)
            for (i, j, b, d), sign in zip(q, f.map.sign, strict=True):
                hi = [i, j, b]
                hi[d] += 1
                self.assertEqual(
                    (k[i, j, b], k[tuple(hi)]),
                    (FREE, TUBE) if sign > 0 else (TUBE, FREE),
                )

    def test_pressure_tissue_and_blood_share_one_clock(self):
        from drillbench.studio.suction_window import SuctionWindow, Command
        from drillbench.studio.surface_aspiration import SurfaceChamber

        run = SuctionWindow(aperture(), "dura", initial_mm=0.05)
        one = SurfaceChamber("dura", initial_mm=0.05)
        run.seed(0.00002)
        for j in range(9):
            cmd = Command(0.05, -80.0) if j < 6 else Command(0.4, None)
            r = run.step(cmd, 0.00025)
            self.assertEqual(r, one.step(cmd, 0.00025))
            self.assertEqual(r.time_s, run.time_s)
            self.assertEqual(run.water.pressure, one.pressure)
            self.assertEqual(run.water.steps, j + 1)
            self.assertEqual(run.water.air, one.air)
        summary = run.report()
        self.assertGreater(summary["events"], 0)
        self.assertGreater(summary["side_ml"], 0.0)
        self.assertGreater(summary["aspirated_ml"], 0.0)
        self.assertGreater(summary["blood"]["aspirated_ml"], 0.0)
        self.assertLess(summary["water_error"], 1e-6)
        self.assertLess(summary["blood_error"], 1e-6)
        self.assertLess(summary["volume_error"], 1e-6)
        self.assertEqual(summary["wall_leak"], 0.0)
        self.assertEqual(summary["time_s"], one.time_s)
        self.assertRaises(ValueError, run.seed, 0.00002)

    def test_zero_command_keeps_the_blood_out_of_the_tube(self):
        from drillbench.studio.suction_window import SuctionWindow, Command

        run = SuctionWindow(aperture(), "ligament", initial_mm=0.15)
        run.seed(0.00002)
        run.step(Command(0.15, None), 0.00025)
        s = run.report()
        self.assertEqual(s["events"], 0)
        self.assertEqual(s["blood"]["aspirated_ml"], 0.0)
        self.assertGreater(s["blood"]["liquid_ml"], 0.0)
        self.assertLess(s["blood_error"], 1e-6)
        self.assertEqual(s["aspirated_ml"], 0.0)

    def test_clamped_specimen_keeps_the_same_stroke_but_cannot_be_pulled_up(self):
        from drillbench.studio.suction_window import SuctionWindow, Command

        a = aperture()
        live = SuctionWindow(a, "ligament", initial_mm=0.075)
        fixed = SuctionWindow(a, "ligament", initial_mm=0.075, restrained=True)
        for obj in (live, fixed):
            obj.seed(2e-5)
        cmd = Command(0.05, -40.0)
        for i in range(12):
            left = live.step(cmd)
            right = fixed.step(cmd)
            self.assertAlmostEqual(left.offset_mm, right.offset_mm)
            self.assertAlmostEqual(right.offset_mm, max(0.05, 0.075 - 0.0125 * (i + 1)))
            self.assertEqual(right.displacement_mm, 0.0)
            self.assertEqual(right.normal_mn, 0.0)
            self.assertEqual(right.contact, False)
            self.assertGreater(right.flow.seal_mn, 0.0)
        self.assertGreater(live.report()["events"], 0)
        self.assertGreater(
            fixed.report()["aspirated_ml"], live.report()["aspirated_ml"]
        )
        self.assertEqual(fixed.report()["events"], 0)
        self.assertGreater(fixed.report()["peak_support_mn"], 0.0)
        self.assertEqual(live.report()["peak_support_mn"], 0.0)

    def test_invalid_openings_do_not_replace_the_installed_map(self):
        from drillbench.studio.suction_window import LipFlow

        a = aperture()
        f = LipFlow(a.box)
        f.connect(a.stock, 0.3, np.ones(64))
        installed = f.map
        original = f.pose
        for gates in (
            np.ones(63),
            np.full(64, np.nan),
            np.array([]),
            np.full(128, -1.0),
        ):
            self.assertRaises(ValueError, f.connect, a.stock, 0.75, gates)
            self.assertIs(f.map, installed)
            self.assertEqual(f.pose, original)

    def test_replay_does_not_confuse_throughput_and_tracer_removal(self):
        from copy import deepcopy
        from scripts.research.suction_window_study import run, Case, audit, SEED_ML

        c = Case("dura", "free", 3, 250)
        row = run(c, aperture(), "sim")
        audit(c, row)
        self.assertEqual(row["summary"]["pressure_steps"], 176)
        self.assertEqual(len(row["field_digest"]), 64)
        self.assertGreater(row["summary"]["aspirated_ml"], SEED_ML)
        self.assertGreater(row["diagnostics"]["impulse_mn_s"], 0.0)
        self.assertGreater(row["diagnostics"]["blood_fraction"], 0.0)
        for name in ["impulse_mn_s", "blood_fraction", "uptake_ml"]:
            bad = deepcopy(row)
            bad["diagnostics"][name] = 2.0
            self.assertRaises(ValueError, audit, c, bad)
        wrong = deepcopy(row)
        wrong["summary"]["blood"]["storage_ml"] += 1e-8
        self.assertRaises(ValueError, audit, c, wrong)
        wrong = deepcopy(row)
        wrong["summary"]["no_bottom_ml"] = wrong["summary"]["side_ml"] + 0.01
        self.assertRaises(ValueError, audit, c, wrong)
