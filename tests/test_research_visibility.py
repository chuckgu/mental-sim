"""Optical mass and sampling tests independent of the wet policy controls."""

import unittest
import numpy as np
from drillbench.studio.current import Chamber, Fluid, Boundary, FREE
from drillbench.studio.cloud import (
    MINERAL,
    MARROW,
    DEPOSITED,
    SUSPENDED,
    ASPIRATED,
    EXITED,
    Source,
)
from drillbench.studio.particles import Particles
from drillbench.studio.visibility import Aperture, sight, half_mask
from drillbench.studio.turbidity import ROI, clarity, floor_view
from scripts.research.optics import uniform, flat


def particles(flow, points, phases, status):
    n = len(points)
    p = Particles(
        flow,
        Source(
            np.zeros(n),
            np.array(points),
            np.zeros((n, 3)),
            np.full(n, 0.015),
            np.where(np.array(phases) == MINERAL, 2000.0, 980.0),
            np.full(n, 0.003),
            np.array(phases),
        ),
    )
    p.end = n
    p.status.assign(np.array(status, np.int32))
    return p


class AreaTests(unittest.TestCase):
    def test_uniform_cloud_across_all_three_pitches(self):
        for n in (3, 6, 9):
            with self.subTest(n=n):
                r = uniform(n)
                self.assertAlmostEqual(r["normal_true"], 0.273, places=4)
                self.assertLess(abs(r["normal"] - 0.273), 0.02)
                self.assertLess(abs(r["camera"] - r["camera_true"]), 0.02)
                self.assertLess(r["area_error"], 1.0e-6)
                self.assertLess(r["half_area_error"], 1.0e-6)
                self.assertEqual(r["half_count"], 5000)

    def test_ceiling_material_is_in_the_ledger_but_behind_the_lens(self):
        from drillbench.scope.optics import CAM
        from drillbench.studio.lamina import TOP

        eye, ray = CAM.origin - TOP, CAM.axes[2]
        f = Fluid(Chamber())
        f.update(None, Boundary(tip=(0, 0, 40), irrigation=0.0))
        for kind in (MARROW, MINERAL):
            point = eye + ray * (7.9999 - eye[2]) / ray[2]
            p = particles(f, [point] * 8, [kind] * 8, [SUSPENDED] * 8)
            if kind == MARROW:
                p.source.diameter_mm[:] = 0.1
            m = Aperture(p)
            x = p.position.numpy().copy()
            self.assertEqual(clarity(m.observe()), 1.0)
            self.assertEqual(clarity(m.half_tau), 1.0)
            self.assertAlmostEqual(m.roof_mm3, 0.024)
            np.testing.assert_array_equal(x, p.position.numpy())
            self.assertLess(m.area_error(), 1.0e-6)
            self.assertLess(m.area_error(half=True), 1.0e-6)
            for z in (7.95, 7.5):
                x[:] = eye + ray * (z - eye[2]) / ray[2]
                p.position.assign(x)
                self.assertLess(clarity(m.observe()), 1.0)
                self.assertAlmostEqual(m.roof_mm3, 0.0)
                self.assertLess(m.area_error(), 1.0e-6)
                self.assertLess(m.area_error(half=True), 1.0e-6)
            x[:, 2] = 7.998
            p.position.assign(x)
            p.status.assign(
                np.array([SUSPENDED, DEPOSITED, EXITED, ASPIRATED] * 2, np.int32)
            )
            m.observe()
            self.assertAlmostEqual(m.roof_mm3, 0.006)
            self.assertEqual(m.fields[0].numpy().sum(), 0)
            self.assertEqual(m.fields[1].numpy().sum(), 0)
            self.assertGreater(m.fields[2].numpy().sum(), 0)
            self.assertLess(m.area_error(), 1.0e-6)

    def test_solid_barrier_blocks_the_back_and_keeps_the_weight(self):
        f = Fluid(Chamber(1 / 9))
        x, y, z = f.box.xyz
        slab = np.broadcast_to(abs(x) < 0.05, f.box.shape)
        f.update(
            slab, Boundary(tip=(3.0, 2.0, 2.0), mouth=(0.0, -3.0, 0.5), irrigation=0.0)
        )
        p = particles(
            f,
            [
                [-0.085, 0.0, 0.0],
                [-0.085, 0.0, 0.42],
                [-0.085, 0.0, -0.35],
                [1.0, 3.0, -1.0],
                [1.0, 2.0, -1.0],
            ],
            [MINERAL, MARROW, MINERAL, MINERAL, MARROW],
            [SUSPENDED, SUSPENDED, DEPOSITED, ASPIRATED, EXITED],
        )
        meter = Aperture(p)
        meter.observe()
        shape = f.box.shape
        solid = f.kind.numpy() != FREE
        for field, amount in zip(meter.fields, [0.6, 0.6, 0.3], strict=True):
            a = field.numpy()
            self.assertEqual(a.shape, shape)
            self.assertAlmostEqual(a.sum() / meter.scale, amount, places=7)
            self.assertFalse(a[solid].any())
            self.assertFalse(a[np.broadcast_to(x >= 0, shape)].any())
            self.assertGreater(np.count_nonzero(a), 1)
        self.assertLess(meter.area_error(), 1.0e-6)
        self.assertLess(meter.area_error(half=True), 1.0e-6)

    def test_clearance_redistributes_near_burr_and_cannula(self):
        f = Fluid(Chamber(1 / 6))
        f.update(
            None, Boundary(tip=(0.0, 0.0, 0.0), mouth=(4.0, 0.0, 0.0), irrigation=0.0)
        )
        p = particles(
            f,
            [[1.7, 0.0, 0.0], [3.0, 0.0, 0.42], [2.0, 0.0, 7.93]],
            [MINERAL, MARROW, MINERAL],
            [SUSPENDED, SUSPENDED, DEPOSITED],
        )
        m = Aperture(p)
        m.observe()
        for field in m.fields:
            self.assertFalse(field.numpy()[f.kind.numpy() != FREE].any())
        self.assertLess(m.area_error(), 1e-6)

    def test_mask_is_repeatable_and_preserves_common_prefix(self):
        a = half_mask(120021, 120015)
        b = half_mask(120115, 120015)
        np.testing.assert_array_equal(a[:120015], b[:120015])
        self.assertEqual(int(a.sum()), 60011)
        self.assertEqual(int(b.sum()), 60058)
        np.testing.assert_array_equal(a, half_mask(120021, 120015))


class FloorCoverTests(unittest.TestCase):
    def test_optical_bracket_only_halves_suspension_along_each_open_ray(self):
        ref = np.full(ROI.shape, -1.0)
        ref[73, 70:74] = 5.0
        current = ref.copy()
        current[73, 73] = -1.0
        tau = np.zeros((*ROI.shape, 2))
        # First ray has two species and a coating, the next is clear,
        # the third has a coating only, and the last is tool-occluded.
        tau[73, 70] = np.log(2)
        bed = np.zeros(ROI.shape)
        bed[73, [70, 72]] = np.log(2)
        v = sight(ref, current, tau, bed, 4.78)
        self.assertAlmostEqual(v.visible, (0.125 + 1 + 0.5) / 4)
        self.assertAlmostEqual(v.visible_q1, (0.25 + 1 + 0.5) / 4)
        self.assertIsNone(sight(ref, current, tau, bed, 6).visible_q1)
        self.assertEqual(
            sight(ref, current, tau * 0, bed, 4.78).visible_q1,
            sight(ref, current, tau * 0, bed, 4.78).visible,
        )
        self.assertLess(clarity(tau), clarity(tau * 0.5))

    def test_uniform_coating(self):
        for n in (3, 6, 9):
            for amount in (0.25, 1.0, 5.0, 7.0):
                r = flat(n, amount)
                self.assertLess(abs(r["visible"] / np.exp(-amount) - 1.0), 0.02)
                self.assertLess(abs(r["camera"] / r["camera_true"] - 1.0), 0.02)
                self.assertLess(r["area_error"], 1.0e-6)
                self.assertEqual(r["clarity"], 1.0)
                if amount >= 5.0:
                    self.assertLess(r["visible"], 0.01)
                    self.assertLess(r["camera"], 0.01)

    def test_same_ray_integral_and_no_deposits_equals_original(self):
        ref = np.full(ROI.shape, -1.0)
        ref[73, 70:74] = 5.0
        current = ref.copy()
        current[73, 73] = -1.0
        tau = np.zeros((*ROI.shape, 2))
        tau[73, 71:73, 0] = np.log(2.0)
        coat = np.zeros(ROI.shape)
        v = sight(ref, current, tau, coat, 4.78)
        self.assertEqual(
            (v.rays, v.open, v.visible), floor_view(ref, current, tau, 4.78)
        )
        self.assertEqual(v.cover, 0.0)
        coat[73, 70:72] = np.log(2.0)
        r = sight(ref, current, tau, coat, 4.78)
        self.assertAlmostEqual(r.visible, (0.5 + 0.25 + 0.5) / 4)
        self.assertAlmostEqual(r.cover, 0.25)
        self.assertAlmostEqual(r.haze, 0.25)
        self.assertIsNone(sight(ref, current, tau, coat, 6.0).visible)
        self.assertLess(clarity(tau), 1.0)
