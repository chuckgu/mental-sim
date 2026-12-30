"""Transmission, bed coverage and blood share the incident ray, not averages."""

import unittest
import numpy as np
from drillbench.studio.current import Boundary, FREE
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.particles import Particles
from drillbench.studio.visibility import Aperture
from drillbench.studio.blood import Blood
from drillbench.studio.cloud import Source
from drillbench.studio.blood_optics import channels, beer, PathLength, observe
from drillbench.studio.turbidity import ROI
from scripts.research.optics import rays


def sample(height, concentration):
    f = PressureFlow()
    stock = np.broadcast_to(f.box.xyz[2] < height, f.box.shape)
    f.geometry(stock, Boundary(tip=(0.0, 0.0, 18.0), irrigation=0.0))
    blood = Blood(f)
    blood.seed(np.where(f.kind.numpy() == FREE, concentration, 0))
    source = Source(
        np.array([100.0]),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([0.055]),
        np.array([2000.0]),
        np.array([0.0001]),
        np.array([0]),
    )
    meter = Aperture(Particles(f, source))
    return meter, PathLength(blood, meter)


class Optics(unittest.TestCase):
    def test_rgb_bands_in_a_9mm_homogeneous_bath(self):
        for rate, green in [(0.0, 1.0), (0.5, 0.594), (2.0, 0.1245)]:
            path = 9.3 * rate / 200.0
            t = beer(path)
            np.testing.assert_allclose(
                t, np.exp(-np.array([2.9, 22.4, 32.8]) * path), rtol=0.02
            )
            self.assertAlmostEqual(t[1], green, delta=0.005)
            self.assertGreaterEqual(t[0], t[1])
            self.assertGreaterEqual(t[1], t[2])
        for bad in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                beer(bad)

    def test_combine_per_ray_before_averaging(self):
        # Both particles and blood occupy only one of the two rays.
        z = channels(np.array([2.0, 0.0]), np.array([0.1, 0.0]), 2)
        expected = np.mean(
            beer(np.array([0.1, 0.0])) * np.exp(np.array([-2.0, 0.0]))[:, None], axis=0
        )
        np.testing.assert_allclose(z.combined, expected)
        self.assertGreater(z.combined[1], z.blood[1] * z.dust[1] + 0.1)
        obscured = channels(np.array([2.0, 0.0]), np.array([0.1, 0.0]), 4)
        np.testing.assert_allclose(obscured.combined, np.array(z.combined) * 0.5)
        self.assertIsNone(channels(np.zeros(0), np.zeros(0), 0))
        self.assertEqual(
            channels(np.zeros(0), np.zeros(0), 4).combined, (0.0, 0.0, 0.0)
        )

    def test_actual_ray_clips_to_the_water_and_ends_at_the_cut_wall(self):
        for c in (0.0, 0.0025, 0.01):
            meter, path = sample(0, c)
            obs = observe(meter, path, 0.0)
            v = rays()[ROI]
            # A horizontal stock surface clips every central ray at z=0.
            # Outer rays may enter through the side, so also clip to walls.
            from drillbench.scope.optics import CAM
            from drillbench.studio.lamina import TOP

            p = CAM.origin - TOP
            b = meter.cloud.water.box
            enter = np.max(np.minimum((b.lower - p) / v, (-b.lower - p) / v), axis=1)
            exit = np.minimum(
                np.min(np.maximum((b.lower - p) / v, (-b.lower - p) / v), axis=1),
                -p[2] / v[:, 2],
            )
            expected = c * np.maximum(0.0, exit - enter)
            np.testing.assert_allclose(path.mm[ROI], expected, atol=2e-6, rtol=1e-4)
            self.assertEqual(obs.field.dust, (1.0, 1.0, 1.0))
            np.testing.assert_allclose(
                obs.field.combined, beer(expected).mean(axis=0), rtol=0.02
            )
            self.assertIsNotNone(obs.floor)
            self.assertEqual(obs.floor.dust, (1.0, 1.0, 1.0))
            np.testing.assert_allclose(obs.floor.combined, obs.floor.blood)
            self.assertEqual(obs.field.combined, obs.field_q1.combined)
