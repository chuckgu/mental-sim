"""Manufactured channel for separating advection, power fraction and flow."""

from unittest import TestCase
import numpy as np

from scripts.research.thermal_channel import (
    channel,
    exposure,
    rates,
    plan,
    probes,
    DISTANCES,
)
from drillbench.studio.thermometry import Electrode


class ThermalChannel(TestCase):
    def test_flow_is_volume_per_minute_not_a_pump_pressure(self):
        for n in (3, 6):
            for q in (0.0, 50.0, 100.0, 150.0):
                t, _, _ = channel(q, Electrode(), n=n)
                f = t.carrier.water
                speed = f.face.numpy()[:, 1:-1, 1:-1, 0]
                np.testing.assert_allclose(
                    speed[:-1].sum(axis=(1, 2)) * f.box.pitch**2 * 0.06, q, rtol=1e-6
                )
                self.assertEqual(np.max(np.abs(speed[-1])), 0.0)
                self.assertEqual(t.labels[:, :, t.pad + 1 :].max(), 0)

    def test_cross_section_sampling_at_both_distance_origins(self):
        for n in (3, 6):
            t, x, y = channel(0.0, Electrode(), n=n)
            a = t.carrier.heat.temperature.numpy()
            for k in range(1, a.shape[2] - 1):
                a[1:-1, 1:-1, k] = 40.0 + x[:, None] + 0.5 * y[None, :] + (k - 0.5) / n
            a = probes(a, x, 1.5)
            np.testing.assert_allclose(a[0], 40.0 + 1 / 3 + DISTANCES, atol=1e-10)
            np.testing.assert_allclose(a[1], 41.5 + 1 / 3 + DISTANCES, atol=1e-10)

    def test_sham_and_hot_energy(self):
        for q in (0.0, 150.0):
            off = exposure(q, power=0.0, duration=0.02)
            on = exposure(q, power=20.0, duration=0.02)
            self.assertEqual(off["omega_mm"], 0.0)
            self.assertEqual(off["dose_mm"], 0.0)
            self.assertGreater(on["peak_centre_c"][0], off["peak_centre_c"][0])
            self.assertLess(on["relative"], 1e-6)
            self.assertAlmostEqual(on["energy"]["saline_j"], 0.26)
            self.assertAlmostEqual(on["energy"]["tissue_j"], 0.14)
            self.assertEqual(on["energy"]["fluid"]["portal_j"] > 0, q > 0)
            self.assertEqual(off["energy"]["fluid"]["portal_j"] > 0, q > 0)

    def test_prespecified_crossed_rates_are_kept_and_never_pooled(self):
        series = list(plan())
        self.assertEqual(len(series), len(set((k, str(p)) for k, p in series)))
        for key in {k for k, p in series}:
            self.assertEqual(
                sorted(p["rate"] for k, p in series if k == key), list(rates)
            )
        self.assertTrue(
            {0.2, 0.35, 0.5}.issubset({p.get("share", 0.35) for _, p in series})
        )
        for rate in (-1.0, np.nan):
            with self.assertRaises(ValueError):
                exposure(rate, duration=0.01)

    def test_both_conditions_keep_the_same_input_power_and_flow(self):
        for n in (3, 6):
            wet, dry = (
                exposure(50.0, n=n, covered=cover, duration=0.04, tail=0.02)
                for cover in (False, True)
            )
            self.assertEqual(wet["speed_mm_s"], dry["speed_mm_s"])
            for key in ("tissue_j", "saline_j"):
                self.assertEqual(wet["energy"][key], dry["energy"][key])
            self.assertGreater(
                dry["energy"]["solid_delta_j"], wet["energy"]["solid_delta_j"]
            )
            for r in (wet, dry):
                self.assertEqual(r["tail_s"], 0.02)
                self.assertEqual(r["crossing_s"], [None] * 3)
                self.assertLess(r["relative"], 1e-6)
