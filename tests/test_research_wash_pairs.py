"""Matching uses the same offsets across grids and never drops failures."""

from unittest import TestCase

from scripts.research.wash_pairs import pair_grids, compare, reversals, measures


def history(v, alt=None, delay=None, fail=False):
    w = v if alt is None else alt
    r = dict(
        failure="tool_collision" if fail else None,
        recovery_s=delay,
        recovery_s_q1=delay,
        aspirated=v / 2,
        floor_mm3=v / 4,
    )
    for k in ("end_floor_visible", "mean_transmission", "cut_transmission"):
        r[k], r[k + "_q1"] = v, w
    return r


def cell(choice, offsets, rows):
    return dict(
        path="sweep", choice=choice, withdraw=True, offset_us=offsets, measurements=rows
    )


class CounterfactualChecks(TestCase):
    def test_repeating_only_one_arm_does_not_create_new_pairs(self):
        offsets = list(range(0, 10000, 1000))
        x = cell(
            "inside",
            offsets + list(range(500, 10000, 1000)),
            [history(0.2, 0.9)] * 10 + [history(1.0)] * 10,
        )
        y = cell("none", offsets, [history(0.4, 0.8)] * 10)
        self.assertIn("end_floor_visible", reversals(x, y, primary=True))
        self.assertFalse(reversals(x, y, primary=False))
        self.assertFalse(reversals(x, x, primary=True))

    def test_censored_and_collision_records_keep_their_denominator(self):
        y = measures(
            [history(0.3, delay=0.6), history(0.5, delay=0.1, fail=True), history(0.1)]
        )
        self.assertAlmostEqual(y["recovered"], 1 / 3)
        self.assertIsNone(y["median_s"])
        self.assertAlmostEqual(y["end_floor_visible"], 0.3)
        z = measures([history(0.3, delay=0.6), history(0.1, delay=0.7), history(0.1)])
        self.assertAlmostEqual(z["median_s"], 0.7)

    def test_grid_delta_cannot_be_attributed_to_a_policy(self):
        x = cell(
            "beside", [0, 1000, 3000, 6000], [history(x) for x in (0.4, 1.0, 0.3, 0.5)]
        )
        y = cell("beside", [6000, 3000, 0], [history(x) for x in (0.8, 0.6, 0.7)])
        first = pair_grids(x, y)
        self.assertAlmostEqual(first["coarse"]["end_floor_visible"], 0.4)
        self.assertAlmostEqual(first["fine"]["end_floor_visible"], 0.7)
        second = pair_grids(
            cell("none", [0, 3000, 6000], [history(0.42)] * 3),
            cell("none", [0, 3000, 6000], [history(0.46)] * 3),
        )
        result = compare(first, second, "end_floor_visible")
        self.assertTrue(result["inverted"])
        self.assertTrue(result["grid_exceeds_gap"])
        self.assertIsNone(compare(first, second, "median_s"))
        for remap in ([0, 3000, 5000], [0, 3000, 3000], [0, 3000]):
            with self.assertRaises(ValueError):
                pair_grids(x, {**y, "offset_us": remap})
        with self.assertRaises(ValueError):
            pair_grids(x, {**y, "withdraw": False})
