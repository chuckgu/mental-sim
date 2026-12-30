"""New momentum solver must move water without creating boundary flux."""

import unittest
from drillbench.studio.current import Fluid, Chamber
from drillbench.studio.momentum import Momentum
from scripts.research.momentum import jet, EMPTY


class JetTests(unittest.TestCase):
    def test_open_jet_and_control(self):
        # Empty fixture at t=0.2 s, all axial planes in its first 10 mm.
        old = Fluid(Chamber())
        old.update(None, EMPTY)
        self.assertLess(jet(old)["centre"][-1], 0.1)
        flow = Momentum(Chamber())
        for _ in range(200):
            flow.update(None, EMPTY, dt=0.001)
        report = jet(flow)
        self.assertGreaterEqual(report["min_core"], 0.9)
        self.assertGreaterEqual(report["min_momentum"], 0.9)
        self.assertLessEqual(report["max_momentum"], 1.1)
        self.assertLess(flow.check().relative, 1e-6)

    def test_two_plate_transients(self):
        from scripts.research.momentum import plates

        for n in (12, 24):
            for row in plates(n):
                self.assertLess(row["max_relative"], 0.05)
                self.assertLess(row["flow_relative"], 0.05)

    def test_slowed_rotor_leaves_a_decaying_wake(self):
        import numpy as np
        from drillbench.studio.current import Boundary

        b = Chamber()
        rotor = Boundary(irrigation=0.0, rpm=80000.0)
        stop = Boundary(irrigation=0.0)
        stock = np.broadcast_to(b.xyz[2] < 0, b.shape)
        f = Momentum(b)
        f.update(stock, rotor)
        for _ in range(60):
            f.update(None, rotor)
        active = np.linalg.norm(f.velocity.numpy())
        f.update(None, stop)
        first = np.linalg.norm(f.velocity.numpy())
        self.assertGreater(first, 0.0)
        self.assertLess(first, active)
        for _ in range(50):
            f.update(None, stop)
        self.assertLess(np.linalg.norm(f.velocity.numpy()), first)
        self.assertEqual(f.check().wall_leak, 0.0)
        f.update(None, stop, reset=True)
        self.assertEqual(np.linalg.norm(f.velocity.numpy()), 0.0)

    def test_changed_geometry_and_port_commands_are_applied(self):
        from drillbench.studio.current import Boundary
        import numpy as np

        b = Chamber()
        f = Momentum(b)
        x, y, z = b.xyz
        stock = np.broadcast_to(z < 0.0, b.shape)
        f.update(stock, Boundary(rpm=80000.0))
        cavity = stock & (x * x + y * y < 3.0) & (z > -2.0)
        after = stock & ~cavity
        bc = Boundary(rpm=80000.0, mouth=(3.0, 0.0, 1.0), suction=120.0)
        f.update(after, bc)
        for _ in range(10):
            f.update(None, bc)
        r = f.check()
        self.assertLess(r.relative, 1.0e-6)
        self.assertEqual(r.wall_leak, 0.0)
        self.assertLessEqual(r.peak_divergence, 1.0)
        self.assertGreater(np.abs(f.velocity.numpy()[cavity]).max(), 1.0)
        f.update(None, Boundary(rpm=0.0, mouth=(3.0, 0.0, 1.0), suction=0.0))
        self.assertEqual(f.check().suction, 0.0)
        self.assertAlmostEqual(f.check().portal, 170.0, places=4)

    def test_reject_an_unstable_viscous_step_and_invalid_clocks(self):
        from drillbench.studio.bath import Resolution

        for kw in [
            dict(offset_s=0.01),
            dict(offset_s=-0.001),
            dict(inertia=2),
            dict(pitch=0.1, coupling_s=0.002),
            dict(coupling_s=0.0001),
        ]:
            with self.assertRaises(ValueError):
                Resolution(**kw)
        f = Momentum(Chamber(0.1))
        with self.assertRaises(ValueError):
            f.update(None, EMPTY, dt=0.002)

    def test_time_history_only_does_not_produce_a_free_jet(self):
        from drillbench.studio.bath import Resolution

        with self.assertRaises(ValueError):
            Resolution(inertia=False, convection=True)
        stokes = Momentum(Chamber(), convection=False)
        for _ in range(200):
            stokes.update(None, EMPTY)
        self.assertLess(jet(stokes)["centre"][-1], 0.2)
        self.assertLess(stokes.check().relative, 1.0e-6)

    def test_pump_induces_inflow_without_an_external_source(self):
        from scripts.research.momentum import spin_down

        record = spin_down(3, 80000.0)
        sustained, first, late = (record["history"][k] for k in (2, 3, -1))
        self.assertGreater(sustained["down_ml_min"], 0.0)
        self.assertLess(sustained["swirl_mm5_s"], 0.0)
        self.assertGreater(first["down_ml_min"], 0.0)
        self.assertLess(late["down_ml_min"], first["down_ml_min"])
        for t in record["history"]:
            self.assertLess(abs(t["net_plane_ml_min"]), 0.1)
