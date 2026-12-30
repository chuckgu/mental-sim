"""The accelerated field must solve the same finite-volume network."""

from unittest import TestCase
import numpy as np

from scripts.research.rf_speed import geometry
from drillbench.studio.rf_field import Conductor
from drillbench.studio.rf_fast import Native
from drillbench.studio.rf_media import conductivity_map


class Stencil(TestCase):
    def compare(self, a, b):
        self.assertLessEqual(a.error, 1.0e-7)
        self.assertLessEqual(b.error, 1.0e-7)
        self.assertLessEqual(abs(a.impedance_ohm / b.impedance_ohm - 1), 1.0e-8)
        self.assertLessEqual(np.abs(a.fractions - b.fractions).sum(), 1.0e-7)

    def test_uneven_box_both_geometries_heterogeneity_and_dry_front(self):
        for n, shape, h in (
            (3, "coaxial", 0.0),
            (4, "split", 0.88),
            (5, "split", 0.0),
            (6, "coaxial", 0.4),
        ):
            g = geometry(n, shape, h)
            ref = Conductor(g.wet | (g.labels != 0), g.metal, 1 / n)
            trial = Native(ref)
            gen = np.random.default_rng(134)
            blood = gen.random(g.wet.shape)
            sigma = conductivity_map(g.labels, g.wet, blood)
            front = gen.random(g.wet.shape) < 0.22
            for s in (sigma, np.where(front, 1.0e-4 * sigma, sigma), sigma):
                a = ref.solve(s)
                b = trial.solve(s)
                self.compare(a, b)
                self.assertFalse(b.fractions.flags.writeable)

    def test_unit_cross_section_and_disconnected_voxels(self):
        for columns in (1, 2, 4, 13, 33, 104):
            g = np.zeros((columns + 2, 2, 3), np.int8)
            g[0, 0, 0] = 1
            g[-1, 0, 0] = -1
            medium = np.zeros_like(g, bool)
            medium[1:-1, 0, 0] = True
            medium[:, 1, 2] = True
            ref = Conductor(medium, g, 0.25)
            a = Native(ref)
            s = medium.astype(float)
            self.compare(ref.solve(s), a.solve(s))
            self.assertAlmostEqual(
                a.solve(s).impedance_ohm * 0.25e-3, columns, places=7
            )
            self.assertFalse(a.solve(s).fractions[:, 1, 2].any())

    def test_layers_with_local_loss_of_conductivity_and_determinism(self):
        g = geometry(4, "split", 0.88)
        ref = Conductor(g.wet | (g.labels != 0), g.metal, 0.25)
        sigma = conductivity_map(g.labels, g.wet, np.zeros_like(g.wet, float))
        sigma[:13] *= 1.0e-4
        s = Native(ref).solve(sigma)
        t = Native(ref).solve(sigma)
        np.testing.assert_array_equal(s.fractions, t.fractions)
        self.compare(ref.solve(sigma), s)
        for q in (sigma[:1], -sigma, sigma + 1):
            with self.assertRaises(ValueError):
                Native(ref).solve(q)
