"""Spatial RGB must encode the same combined optical rays as the legacy mean."""

from unittest import TestCase
import numpy as np
from drillbench.studio.blood_optics import channels
from drillbench.studio.turbidity import ROI
from drillbench.studio.field_view import (
    COUNTS,
    combine,
    pack,
    unpack,
    dark_fraction,
    VIEW_SHAPE,
)


class FieldView(TestCase):
    def test_reduce_transmission_not_mean_optical_depth(self):
        tau = np.zeros((*ROI.shape, 2), np.float32)
        tau[::2, :, 0] = 80.0
        t = np.zeros(ROI.shape, float)
        image = combine(tau, t)
        self.assertEqual(image.shape, (36, 36, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image[18, 18, 0], 128)
        self.assertGreater(abs(image[18, 18, 0] / 255.0 - np.exp(-40.0)), 0.49)
        self.assertFalse(image.flags.writeable)
        with self.assertRaises(ValueError):
            image.setflags(write=True)

    def test_camera_reconstructs_conventional_mean_to_half_a_level(self):
        rng = np.random.default_rng(9)
        tau = rng.random((*ROI.shape, 2), dtype=np.float32) * 0.6
        length = rng.random(ROI.shape) * 0.09
        image = combine(tau, length)
        true = channels(tau.sum(axis=2)[ROI], length[ROI], int(ROI.sum())).combined
        self.assertEqual(int(COUNTS.sum()), int(ROI.sum()))
        estimates = (
            np.average(image.reshape((-1, 3)), axis=0, weights=COUNTS.ravel()) / 255.0
        )
        np.testing.assert_allclose(estimates, true, rtol=0, atol=0.5 / 255.0)
        self.assertGreater(estimates[0], estimates[1])
        self.assertGreater(estimates[1], estimates[2])
        tau[~ROI] = 20.0
        length[~ROI] = 1.0
        np.testing.assert_array_equal(image, combine(tau, length))

    def test_dark_fraction_ignores_outside_and_uses_green_at_half(self):
        clear = combine(np.zeros((*ROI.shape, 2)), np.zeros(ROI.shape))
        self.assertEqual(dark_fraction(clear), 0.0)
        v = clear.copy()
        v[:, :, 0] = 0
        v[18, 18, 1] = 128
        self.assertEqual(dark_fraction(v), 0.0)
        v[18, 18, 1] = 127
        self.assertAlmostEqual(dark_fraction(v), 1.0 / int(np.count_nonzero(COUNTS)))
        self.assertEqual(dark_fraction(np.zeros(VIEW_SHAPE, dtype=np.uint8)), 1.0)

    def test_archive_keeps_every_byte_and_rejects_malformed_observations(self):
        image = combine(np.zeros((*ROI.shape, 2)), np.zeros(ROI.shape))
        s = pack(image)
        self.assertIsInstance(s, str)
        view = unpack(s)
        np.testing.assert_array_equal(view, image)
        self.assertFalse(view.flags.writeable)
        self.assertEqual(view.nbytes * 71, 276048)
        for value in (s[:-2], s + s, "", 42):
            with self.assertRaises(ValueError):
                unpack(value)
        for bad in (image.astype(float), image[1:]):
            with self.assertRaises(ValueError):
                pack(bad)
        with self.assertRaises(ValueError):
            combine(np.zeros((*ROI.shape, 2)), np.full(ROI.shape, np.nan))
