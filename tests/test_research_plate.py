"""Boundary conditions and sub-voxel continuity for breakthrough."""

from math import pi
import unittest
import numpy as np
from drillbench.studio.plate import critical_n, Section, boundary, lens


class Panel(unittest.TestCase):
    def test_cantilever_and_uniform_closed_forms(self):
        r = 1.65
        t = 0.20
        self.assertAlmostEqual(critical_n(t, r, r, "edge"), 134 * t * t / 3)
        self.assertAlmostEqual(critical_n(t, r, r, "clamped"), 4 * pi * 134 * t * t / 3)
        self.assertAlmostEqual(critical_n(t, r, 0.3, "clamped"), 5.0, delta=0.08)
        self.assertLess(
            critical_n(t, r, 0.3, "clamped"), critical_n(t, r, r, "clamped")
        )
        for args in (
            (t, 0, r, "edge"),
            (t, r, 0, "clamped"),
            (t, r, 2.0, "clamped"),
            (t, r, 0.3, "unknown"),
        ):
            with self.assertRaises(ValueError):
                critical_n(*args)

    def test_actual_support(self):
        y, x = np.mgrid[-7:8, -7:8]
        sheet = np.ones_like(x, dtype=bool)
        self.assertEqual(boundary(sheet, 1 / 3, 1.65), "clamped")
        self.assertEqual(boundary(x < 4, 1 / 3, 1.65), "edge")
        self.assertEqual(boundary(x * x + y * y < 6, 1 / 3, 1.65), "island")
        self.assertEqual(boundary(x != 0, 1 / 3, 1.65), "open")
        self.assertEqual(boundary(sheet[4:-4, 4:-4], 1 / 3, 1.65), "unknown")

    def test_subcell_breakthrough_at_both_resolutions(self):
        # Prescribed thinning of the same supported plate under fixed load.
        start = 0.62
        rate = 0.7
        target = 0.20
        force = critical_n(target, 1.65, 0.3, "clamped")
        exact = (start - target) / rate
        for h in (1 / 3, 1 / 6):
            for dt in (0.002, 0.001):
                for i in range(1000):
                    t = i * dt
                    left = np.clip((start - rate * t) / h - np.arange(5), 0.0, 1.0)
                    section = Section.from_column(left, h, 1.65, 0.30, "clamped")
                    if section.failed(force):
                        break
                self.assertAlmostEqual(t, exact, delta=dt + 1e-9)
                self.assertAlmostEqual(
                    section.thickness_mm, start - rate * t, places=11
                )

    def test_load_radius_uniform_and_center(self):
        axis = np.linspace(-1.65, 1.65, 301)
        x, y = np.meshgrid(axis, axis)
        r2 = x * x + y * y
        b = lens(r2, (r2 <= 0.36) * 1.0, axis[1] - axis[0], 1.65)
        self.assertAlmostEqual(b, 0.6, delta=0.002)
        self.assertLess(lens(np.array([0.0]), np.array([1.0]), 1 / 3, 1.65), 0.3)
