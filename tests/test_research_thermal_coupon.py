"""Cylindrical heat source in a fully Cartesian block without changing old drill tasks."""

from unittest import TestCase
import numpy as np
from drillbench.studio.thermometry import Electrode
from scripts.research.thermal_coupon import (
    irradiance,
    depth_of,
    slab,
    pulse,
    comparison,
)


class Reference(TestCase):
    def test_integrate_absorption_over_each_axial_slab(self):
        e = Electrode()
        for n in (3, 6):
            x = np.arange(-4 * n, 4 * n + 1) / n
            w = irradiance(x, x, 5 * n, 1 / n, e)
            self.assertAlmostEqual(w.sum(), 1.0, places=13)
            np.testing.assert_allclose(
                w.sum(axis=(0, 1))[1:] / w.sum(axis=(0, 1))[:-1],
                np.exp(-1 / (n * 0.6)),
                atol=1e-12,
            )
            np.testing.assert_allclose(w, w[::-1], atol=1e-13)

    def test_depth_does_not_assume_a_hot_surface(self):
        z = np.arange(0.125, 6, 0.25)
        v = np.exp(3.0 - z)
        v[0] = 0.0
        self.assertAlmostEqual(depth_of(z, v), 3.0)
        self.assertEqual(depth_of(z, 0.1 * np.ones_like(z)), 0.0)
        with self.assertRaises(ValueError):
            depth_of(z, np.ones_like(z))

    def test_material_and_time_discretization_errors_remain_visible(self):
        coarse = slab(1 / 3, 0.001)
        fine = slab(1 / 6, 0.001)
        self.assertLess(fine["max_fraction"], 0.02)
        self.assertLess(fine["max_fraction"], coarse["max_fraction"])
        self.assertLess(fine["energy_relative"], 1e-6)

    def test_small_heater_and_sham_do_not_lose_energy(self):
        for power in (0.0, 20.0):
            report = pulse(0.02, power, n=3, tail_s=0.02)
            self.assertAlmostEqual(report["input_j"], 0.02 * 0.35 * power)
            self.assertAlmostEqual(report["nominal_j"], 0.02 * power)
            self.assertLess(report["relative"], 1e-6)
            self.assertEqual(report["omega_mm"], 0.0)
            self.assertEqual(report["dose_mm"], 0.0)
            self.assertEqual(report["crossing_s"], [None] * 3)
        with self.assertRaises(ValueError):
            pulse(0.019, 20.0, n=3, step_s=0.002)

    def test_never_skip_a_failed_depth_or_time(self):
        a = dict(
            duration_s=1.0,
            nominal_w=20.0,
            share=0.35,
            omega_mm=1.5,
            dose_mm=1.7,
            crossing_s=[0.19, 0.30, 0.64],
        )
        self.assertTrue(comparison(a)["within"])
        for change in (
            dict(omega_mm=1.85),
            dict(dose_mm=2.04),
            dict(crossing_s=[0.19, None, 0.64]),
            dict(crossing_s=[0.19, 0.37, 0.64]),
        ):
            self.assertFalse(comparison(dict(a, **change))["within"])

    def test_one_second_reference_including_twenty_seconds_cooling(self):
        r = pulse(1.0)
        self.assertLess(r["relative"], 1e-6)
        self.assertEqual(r["tail_s"], 20.0)
        self.assertEqual(r["nominal_j"], 20.0)
        self.assertAlmostEqual(r["input_j"], 7.0)
        self.assertGreater(r["evaporative_j"], 0.0)
        self.assertLess(r["boundary_j"], 0.0)
        result = comparison(r)
        self.assertTrue(result["within"], result)
        self.assertEqual(len(result["time_relative"]), 3)

    def test_fine_half_space_at_both_sample_times(self):
        for dt in (0.001, 0.0005):
            for t in (0.25, 1.0):
                r = slab(1 / 12, dt, duration_s=t)
                self.assertTrue(r["within"], r)
                self.assertLess(r["energy_relative"], 1e-6)

    def test_every_reported_pulse_and_every_failed_boundary_are_retained(self):
        from pathlib import Path
        import json
        from scripts.research.thermal_checks import plan

        data = json.loads(
            (
                Path(__file__).resolve().parents[1] / "benchmarks/thermal_coupon.json"
            ).read_text()
        )
        self.assertEqual(len(data["pulses"]), 43)
        for (kind, args), record in zip(plan(), data["pulses"], strict=True):
            self.assertEqual(kind, record["series"])
            self.assertEqual(record["pitch_mm"], 1 / args["n"])
            self.assertEqual(record["duration_s"], args["duration_s"])
            self.assertLess(record["relative"], 1e-6)
            self.assertAlmostEqual(
                record["input_j"] + record["saline_excluded_j"],
                record["nominal_j"],
                places=9,
            )
            if kind != "sensitivity":
                self.assertEqual(record["comparison"], comparison(record))
                if kind != "cooling" or record["covered"]:
                    self.assertTrue(record["comparison"]["within"])
        misses = [
            r for r in data["pulses"] if not r.get("comparison", {}).get("within", True)
        ]
        self.assertEqual(
            {(r["nominal_w"], r["pitch_mm"]) for r in misses},
            {(w, h) for w in (10, 20) for h in (1 / 3, 1 / 6)},
        )
        self.assertTrue(all(r["h_w_m2_k"] == 9000 and not r["covered"] for r in misses))
        self.assertEqual(len(data["step"]), 20)
        for s in data["step"]:
            self.assertEqual(s["within"], s["max_fraction"] <= 0.02)
            self.assertLess(s["energy_relative"], 1e-6)
        self.assertEqual(sum(not s["within"] for s in data["step"]), 6)
