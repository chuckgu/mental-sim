from dataclasses import replace
from unittest import TestCase

from drillbench.studio.occult import Scenario
from scripts.research.occult_development import arms, Development
from scripts.research.occult_policy import fixtures


class Split(TestCase):
    def test_development_clocks_are_fully_separate_and_precise(self):
        controls = list(arms())
        self.assertEqual(len({a.label for a in controls}), 8)
        self.assertEqual(len(controls), 8)
        self.assertFalse(
            {f.r_out for f in fixtures()} & {a.fixture.r_out for a in controls}
        )
        self.assertEqual(
            {
                (
                    a.fixture.r_out,
                    a.fixture.source,
                    a.fixture.dry,
                ): a.fixture.scenario().offset_ms
                for a in controls
            },
            {
                (0.09, 18.0, False): 1,
                (0.09, 18.0, True): 1,
                (0.09, 38.0, False): 7,
                (0.09, 38.0, True): 7,
                (0.25, 18.0, False): 4,
                (0.25, 18.0, True): 4,
                (0.25, 38.0, False): 1,
                (0.25, 38.0, True): 7,
            },
        )
        for a in controls:
            self.assertEqual((a.strategy, a.wait), ("fixed50", False))
            sc = a.fixture.scenario()
            self.assertIsInstance(sc, Scenario)
            self.assertEqual(sc.lesion.vein, not a.fixture.dry)
            self.assertEqual(sc.lesion.k, 3e-5 if a.fixture.dry else 1e-4)
            self.assertEqual(
                sc.lesion.pressure_mmhg, 8.3 if a.fixture.dry else a.fixture.source
            )
            with self.assertRaises(ValueError):
                replace(sc, r_out=0.143)
            with self.assertRaises(ValueError):
                replace(sc, offset_ms=3)
        with self.assertRaises(ValueError):
            Development(0.143, 28.0, False).scenario()
