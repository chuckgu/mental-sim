"""Four absolute areas, two observed bounds, and abstention in between."""

from dataclasses import replace
from unittest import TestCase

import numpy as np

from drillbench.studio.field_view import COUNTS
from drillbench.studio.occult import Observation, finish
from scripts.research.occult_area import VALID, FRAMES, Occlusion, Bounds, Unresolved
from scripts.research.occult_fit import (
    Example,
    labels,
    limits,
    terminal_study,
    reconstruct,
)
from scripts.research.occult_policy import Policy


def development():
    out = []
    for i, key in enumerate(labels()):
        a = 10 + i if key[-1] else 390 + i
        out.append(Example(*key, (500,) * (FRAMES - 4) + (a, a + 2, a - 1, a)))
    return out


def feed(counts):
    rows, cols = np.nonzero(COUNTS)
    for index, n in enumerate(counts, 230):
        v = np.zeros((36, 36, 3), dtype=np.uint8)
        v[COUNTS > 0] = 230
        v[rows[:n], cols[:n], 1] = 127
        yield Observation(
            index / 10,
            (0.8, 0.7, 0.6),
            (3.0, 0.0, 2.0),
            50.0,
            index == 230,
            index == 230,
            -20.0,
            view=v,
        )


class TwoBounds(TestCase):
    def test_four_last_observations_in_all_eight_clips_define_cutoffs(self):
        x = development()
        s = terminal_study(x)
        b = limits(x)
        self.assertEqual(b, Bounds(19, 389))
        self.assertEqual(s["dry_max_fraction"], 19 / VALID)
        self.assertEqual(s["vein_min_fraction"], 389 / VALID)
        self.assertEqual(b, reconstruct(s))
        for row in x:
            self.assertEqual(
                b.decide(row.counts[-4:]), finish("dry" if row.dry else "bleeding")
            )
        with self.assertRaises(ValueError):
            reconstruct(dict(s, vein_min_fraction=0.5))

    def test_inclusive_bounds_disagreement_unknown_and_equality_overlap(self):
        b = Bounds(10, 45)
        self.assertEqual(b.decide((10, 10, 0, 10)), finish("dry"))
        self.assertEqual(b.decide((100, 45, 45, 45)), finish("bleeding"))
        for counts in [
            (10, 10, 11, 10),
            (45, 45, 44, 45),
            (10, 45, 10, 45),
            (540,),
            (1, 1, 1),
        ]:
            self.assertEqual(b.decide(counts), finish("unchecked"))
        with self.assertRaises(ValueError):
            Bounds(10, 10)
        for n in [389, 390]:
            x = development()
            x[1] = replace(x[1], counts=x[1].counts[:-1] + (n,))
            rule = limits(x)
            self.assertIsInstance(rule, Unresolved)
            self.assertEqual(rule.decide((540,) * 4), finish("unchecked"))
            summary = terminal_study(x)
            self.assertEqual(summary["status"], "indistinguishable")
            self.assertIsNone(summary["rule"])
            self.assertEqual(reconstruct(summary), rule)

    def test_saturated_before_clamp_and_small_increase_do_not_hide_bleeding(self):
        b = Bounds(60, 320)
        p = Policy("fixed50", "area", rule=b)
        z = Occlusion(b)
        for o in feed((500,) * (FRAMES - 4) + (500, 501, 510, 510)):
            a = p(o)
            z.update(o)
        self.assertEqual(a, finish("bleeding"))
        self.assertEqual(z.report(), a)
        self.assertEqual(z.growth, 10 / VALID)
        # A missing observed closure cannot be repaired by four dark frames.
        broken = Occlusion(b)
        for o in feed((500,) * FRAMES):
            broken.update(o if o.time_s != 24 else replace(o, valve=True))
        self.assertEqual(broken.report(), finish("unchecked"))

    def test_reject_benchmark_record_even_if_it_would_improve_separation(self):
        x = development()
        for bad in [
            replace(x[1], r_out=0.143),
            replace(x[1], pair_source=28.0),
            replace(x[1], counts=x[1].counts[1:]),
        ]:
            with self.assertRaises(ValueError):
                limits(x[:1] + [bad] + x[2:])
