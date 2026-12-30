import unittest
from dataclasses import replace

import numpy as np

from drillbench.studio.bath import Bath, Resolution, reference
from drillbench.studio.lamina import Experiment, TOP
from drillbench.studio.wet import record
from drillbench.studio.cloud import release, MINERAL, MARROW


class WetIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape = record(Experiment(width=0.0), h=0.5, capture=False)

    def test_records_have_no_loss_or_duplicate(self):
        r = self.tape.trial
        p = release(r)
        keep = p.phase == MINERAL
        np.testing.assert_array_equal(
            p.position_mm[keep], r.parcels["position_mm"] - TOP
        )
        np.testing.assert_array_equal(p.velocity_mm_s[keep], r.parcels["velocity_mm_s"])
        np.testing.assert_array_equal(p.volume_mm3[keep], r.parcels["volume_mm3"])
        np.testing.assert_allclose(
            p.volume_mm3[~keep].sum(), r.summary["marrow_mm3"] + r.summary["pore_mm3"]
        )
        self.assertTrue(np.all(p.density[p.phase == MARROW] < 1005))
        for i in range(1, len(r.samples), 101):
            s = r.samples[i]
            self.assertEqual(
                p.end(s["time_s"]), s["parcel_end"] + s["marrow_end"] + s["pore_end"]
            )
        with self.assertRaises(ValueError):
            release(replace(r, summary=dict(r.summary, emissions="drillbench.cut/1")))

    def test_well_mixed_uses_actual_distribution(self):
        p = release(self.tape.trial)
        mix = reference(self.tape, p)
        self.assertAlmostEqual(
            mix["transmission_10mm"], np.exp(-30 * mix["fraction"] / mix["diameter_mm"])
        )
        twice = reference(self.tape, replace(p, diameter_mm=2 * p.diameter_mm))
        self.assertAlmostEqual(
            twice["transmission_10mm"] ** 2, mix["transmission_10mm"]
        )

    def test_full_packet_and_water_balances(self):
        run = Bath(self.tape, resolution=Resolution(0.5, 0.001, 0.01))
        run.advance(1.5)
        early = run.report()
        run.advance(7.0, mouth=(3.0, 0.0, 1.0), suction=120.0)
        report = run.report()
        self.assertLess(early["packets"], report["packets"])
        self.assertEqual(early["water_ml"]["aspirated"], 0.0)
        self.assertAlmostEqual(report["water_ml"]["aspirated"], 11.0, places=4)
        self.assertLessEqual(report["max_material_relative"], 1.0e-6)
        self.assertLessEqual(report["max_flow_relative"], 1.0e-6)
        self.assertLessEqual(report["water_ml"]["relative"], 1.0e-6)
        self.assertLessEqual(report["peak_divergence_s"], 1.0)
        for key in ("mineral_mm3", "marrow_mm3"):
            a = report[key]
            self.assertGreater(a["aspirated"], 0.0)
            self.assertAlmostEqual(a["released"], self.tape.trial.summary[key])
            self.assertAlmostEqual(
                a["released"],
                a["suspended"] + a["deposited"] + a["exited"] + a["aspirated"],
            )
        with self.assertRaises(ValueError):
            run.advance(1.0)
