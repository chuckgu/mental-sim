"""The limits for the loss of resistance come from the practice cases alone."""

import unittest

from drillbench.studio.laminotomy import TASK
from drillbench.studio.laminotomy_two import TASK as SECOND
from scripts.research import laminotomy_limits as limits
from scripts.research.laminotomy_outside import practice
from scripts.research.laminotomy_policy import LIMITS


class Halfway(unittest.TestCase):
    def test_between_bone_the_opening_layer_and_the_edges(self):
        rows = [
            [(5.85, 0.99, 0.0), (6.15, 0.83, 5.1), (6.45, 0.42, 9.7), (6.75, 0.2, 13)],
            [(5.85, 0.69, 5.8), (6.15, 0.40, 9.9), (6.45, 0.2, 13.2)],
        ]
        found = limits.halfway(rows)
        self.assertAlmostEqual(found["open"], 0.5 * (0.99 + 0.83))
        self.assertAlmostEqual(found["wide"], 0.5 * (0.69 + 0.42))

    def test_the_second_law_lets_less_resistance_go_at_the_opening(self):
        """The thinnest practice bone. With the limits of version 1 a policy that
        meets a thicker one goes through before it lifts the burr."""
        case = dict(practice(SECOND))["p04.2"]
        first, second, *_ = limits.layers(case)
        self.assertGreater(first[2], 0.0)  # mm2 open after the layer
        self.assertLess(first[1], LIMITS[SECOND].open)
        self.assertGreater(first[1], LIMITS[SECOND].wide)
        self.assertLess(second[1], LIMITS[SECOND].wide)
        self.assertGreater(first[1], 0.65)  # version 1 has 0.57 here
        self.assertGreater(LIMITS[SECOND].open, LIMITS[TASK].open)


if __name__ == "__main__":
    unittest.main()
