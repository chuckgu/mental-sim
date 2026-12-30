"""Size/spacing variability must not create a step at the reporting cutoff."""

from dataclasses import replace
import math
import unittest

import numpy as np
from drillbench.studio.cut import Layer, Mechanism
from drillbench.studio.fragments import COARSE_MM, FragmentLaw
from drillbench.studio.population import Population


class Grains(unittest.TestCase):
    def test_continuous_share_and_surface_moment(self):
        x = Population()
        layer = Layer.TRABECULAR
        h = 1.5
        d = math.sqrt(COARSE_MM**3 / (1.5 * x.law.spacing_mm))
        points = [
            replace(x, law=replace(x.law, thickness_mm=d + eps))
            for eps in (-1e-5, 0.0, 1e-5)
        ]
        coarse = [p.spectrum(layer, h).coarse for p in points]
        self.assertLess(coarse[0], coarse[-1])
        self.assertLess(coarse[-1] - coarse[0], 0.0005)
        s = x.spectrum(layer, h)
        groups = [b for b in s.bins if b.mode == Mechanism.STRUT]
        self.assertGreaterEqual(len(groups), 4)
        self.assertAlmostEqual(
            s.share(Mechanism.STRUT), x.law.spectrum(layer, h).share(Mechanism.STRUT)
        )
        self.assertAlmostEqual(sum(a.volume_fraction for a in s.bins), 1.0)
        mu, sigma = x.log_diameter
        exact = math.exp(-mu - 2.5 * sigma**2)
        quadrature = sum(a.volume_fraction / a.diameter_mm for a in groups) / s.share(
            Mechanism.STRUT
        )
        self.assertAlmostEqual(exact, quadrature, places=10)

    def test_volume_weighted_result_matches_independent_samples(self):
        rng = np.random.default_rng(21)
        p = Population()

        def sample(mean, sd):
            var = np.log1p((sd * p.width / mean) ** 2)
            return rng.lognormal(np.log(mean) - 0.5 * var, np.sqrt(var), 250000)

        d = sample(0.2607, 0.0295)
        length = sample(0.9844, 0.1321)
        volume = 1.5 * d * d * length
        self.assertAlmostEqual(
            volume[volume >= COARSE_MM**3].sum() / volume.sum(),
            sum(w for size, w in p.struts if size >= COARSE_MM),
            delta=0.004,
        )
        self.assertNotEqual(replace(p, width=1).struts, p.struts)
        for kw in (dict(width=0), dict(correlation=-2), dict(width=np.nan)):
            with self.assertRaises(ValueError):
                Population(**kw)

    def test_only_struts_change(self):
        law = FragmentLaw()
        p = Population(law)
        self.assertEqual(law.spectrum(Layer.CORTEX, 5), p.spectrum(Layer.CORTEX, 5))
        self.assertEqual(
            law.spectrum(0, 5, plate_mm=0.2), p.spectrum(0, 5, plate_mm=0.2)
        )
        small = replace(p, law=replace(law, thickness_mm=0.2193, spacing_mm=0.7745))
        self.assertGreater(small.spectrum(0, 1.5).coarse, 0.05)
        self.assertLess(small.spectrum(0, 1.5).coarse, p.spectrum(0, 1.5).coarse)
