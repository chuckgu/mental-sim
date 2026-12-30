from dataclasses import replace
from unittest import TestCase

from scripts.research.occult_calibration import compare, numbers
from scripts.research.occult_development import arms
from scripts.research.occult_fit import Example
from scripts.research.occult_area import FRAMES


class CompareClocks(TestCase):
    def test_compare_signed_bin_counts_in_exact_clock_order(self):
        rows = [
            Example(
                a.fixture.r_out, a.fixture.source, a.fixture.dry, tuple(range(FRAMES))
            )
            for a in arms()
        ]
        refs = [numbers(r) for r in rows]
        self.assertEqual(refs[0][-5:], [0, 67, 68, 69, 70])
        self.assertEqual(compare(rows[::-1], refs), [0] * 40)
        refs[-1][-1] += 2
        self.assertEqual(max(map(abs, compare(rows, refs))), 2)
        refs[-1][-1] += 1
        with self.assertRaises(ValueError):
            compare(rows, refs)

    def test_clock_and_identity_are_fixed_before_count_differences(self):
        rows = [
            Example(a.fixture.r_out, a.fixture.source, a.fixture.dry, (10,) * FRAMES)
            for a in arms()
        ]
        refs = [numbers(r) for r in rows]
        for wrong in (
            refs[:-1],
            refs[:-1] + refs[:1],
            [refs[0][:3] + [3] + refs[0][4:]] + refs[1:],
        ):
            with self.assertRaises(ValueError):
                compare(rows, wrong)
        with self.assertRaises(ValueError):
            compare([replace(rows[0], r_out=0.143)] + rows[1:], refs)
