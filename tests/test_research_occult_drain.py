"""The hidden physical diagnostics must not enter the four decisions."""

import math
from unittest import TestCase
from drillbench.studio.occult import Rig, Feed
from drillbench.studio.hydraulics import Bleeding
from scripts.research.occult_drain import Release, inspect


class ReleaseLaw(TestCase):
    def test_delay_and_remaining_pressure_without_a_source(self):
        r = Release(36.0, 0.463, 0.1, 8.3, 0.0)
        p, m = r.state(7.0)
        self.assertAlmostEqual(p, 36 * math.exp(-7 / (6 * 0.463)))
        self.assertEqual(m, 0.0)
        self.assertIsNone(r.delay_s)
        self.assertEqual(Release(36.0, 0.463, 0.1, 0.0, 0.4).state(7.0), (p, 0.0))

    def test_finitely_suppressed_then_restarts_and_integrates_blood(self):
        r = Release(37.3221, 0.463, 0.1, 8.3, 0.1061)
        p, m = r.state(7.0)
        self.assertAlmostEqual(r.delay_s, 4.18, places=2)
        self.assertAlmostEqual(p, 3.11, places=2)
        a, b = r.state(r.delay_s)
        self.assertAlmostEqual(a, 8.3)
        self.assertAlmostEqual(b, 0.0)
        self.assertGreater(m, 0.0)
        dm = (r.state(7.00001)[1] - r.state(6.99999)[1]) / 2e-5
        self.assertAlmostEqual(dm * 60, 0.1061 * (8.3 - p), places=8)

    def test_equilibrium_has_non_zero_hidden_flow(self):
        p = 28.0 * 0.1 / (0.1 + 1.0 / 0.143)
        r = Release(p, 0.143, 0.1, 28.0, 0.1)
        for t in (0.0, 0.3, 3.0, 7.0):
            net, volume = r.state(t)
            self.assertAlmostEqual(net, p)
            self.assertAlmostEqual(volume, t * p / (60.0 * 0.143))

    def test_every_tick_of_clamped_integrator_and_no_stale_exposure(self):
        circuit = Rig(r_out=0.463)
        feed = Feed(irrigation=False)
        p = 37.3221
        blood = 0.0
        trace = []
        lesion = dict(pressure_mmhg=8.3, k=0.0001, resistance=10.0)
        for i in range(7001):
            if i % 100 == 0:
                trace.append(
                    dict(
                        pressure_mmhg=p,
                        wall_mm2=61.0,
                        vein_open=True,
                        time_s=23 + i / 1000,
                        blood_ml=blood,
                        inlet_ml_min=0.0,
                        suction_ml_min=0.0,
                        action=dict(irrigation=False, valve=False),
                    )
                )
            if i < 7000:
                flow = circuit.step(p, 0.001, feed, Bleeding(8.3, 0.0061, 0.1))
                p = flow.pressure_mmhg
                blood += flow.blood / 60000.0
        out = inspect(trace, circuit, lesion)
        self.assertEqual(out["intervals"], 70)
        self.assertLess(out["max_pressure_error_mmhg"], 0.01)
        self.assertLess(out["max_integrator_error_mmhg"], 1e-8)
        self.assertLess(out["max_integrator_blood_error_ml"], 1e-8)
        self.assertAlmostEqual(out["fraction_of_latent"], 1 - p / 8.3)
        for key, value in [
            ("wall_mm2", 60),
            ("suction_ml_min", 5),
            ("time_s", 23.1),
            ("vein_open", False),
        ]:
            bad = list(trace)
            bad[50] = dict(bad[50], **{key: value})
            with self.assertRaises(ValueError):
                inspect(bad, circuit, lesion)
