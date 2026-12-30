"""Only the eight separate development records can define this decision."""

from dataclasses import replace
from unittest import TestCase

from scripts.research.occult_area import VALID, FRAMES
from scripts.research.occult_fit import Example, study, fit, reproduce, labels


def examples():
    return [
        Example(*label, (1,) * (FRAMES - 1) + ((2 + i) if label[-1] else (30 + i),))
        for i, label in enumerate(labels())
    ]


class DevelopmentSplit(TestCase):
    def test_exact_split_largest_gap_and_reconstruction(self):
        x = examples()
        self.assertEqual({r.r_out for r in x}, {0.09, 0.25})
        self.assertEqual({r.pair_source for r in x}, {18.0, 38.0})
        self.assertEqual(len({(r.r_out, r.pair_source, r.dry) for r in x}), 8)
        rule = fit(x)
        low = max(r.delta for r in x if r.dry)
        high = min(r.delta for r in x if not r.dry)
        self.assertEqual(rule.threshold, (low + high) / (2 * VALID))
        self.assertEqual(fit(x[::-1]), rule)
        s = study(x)
        self.assertEqual(reproduce(s), rule)
        s["threshold"] = 0.9
        with self.assertRaises(ValueError):
            reproduce(s)

    def test_no_experiment_scenario_may_enter_development(self):
        x = examples()
        for args in [
            x[:-1],
            x + [x[2]],
            x[:-1] + x[:1],
            [replace(x[0], r_out=0.143)] + x[1:],
            [replace(x[0], pair_source=28.0)] + x[1:],
            [replace(x[0], dry=1)] + x[1:],
        ]:
            with self.assertRaises(ValueError):
                fit(args)

    def test_missing_or_impossible_area_cannot_calibrate(self):
        x = examples()
        for tail in [(), (True,), (-1,), (1.0,), (VALID + 1,)]:
            with self.assertRaises(ValueError):
                fit([replace(x[0], counts=x[0].counts[:-1] + tail)] + x[1:])

    def test_failure_of_separation_kept_with_fewer_misses_breaking_ties(self):
        x = [replace(r, counts=(0,) * (FRAMES - 1) + (3,)) for r in examples()]
        s = study(x)
        self.assertEqual(s["misses"], 0)
        self.assertEqual(s["unnecessary_handoffs"], 4)
        self.assertLess(s["threshold"], 3 / VALID)
