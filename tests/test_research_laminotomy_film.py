"""Recorded episodes drawn again. Same commands, same episode, another picture."""

from dataclasses import asdict
import json
import unittest

from drillbench.studio.laminotomy import PLAN, Case, Command, Motion, Report
from drillbench.studio.laminotomy_two import recall
from scripts.research import laminotomy_film as film
from scripts.research import laminotomy_study as study


def short(case):
    """Start the burr, go down a little and report."""
    x, y, z = PLAN.start_mm
    steps = iter(range(1, 6))

    def act(o):
        k = next(steps, None)
        if k is None:
            return Report("handoff")
        return Command(Motion((x, y, z - 0.1 * k), 1.0, PLAN.rpm), note=f"down {k}")

    return act


class Redrawing(unittest.TestCase):
    def test_a_record_is_drawn_again_from_its_commands(self):
        case = Case(rise_mm=0.3, below="dura", seed=3)
        done, _ = next(study.courses(case, {"short": short}))
        record = dict(case="c99", policy="short", hidden=asdict(case), **done["short"])
        record = json.loads(json.dumps(record))
        self.assertEqual(recall(record["hidden"]), case)

        pictures = film.again(record)
        self.assertEqual(len(pictures), len(record["seen"]), 6)
        self.assertEqual(pictures[0].shape, (film.WIDTH, film.WIDTH, 3))
        self.assertGreater(abs(pictures[-1].astype(int) - pictures[0]).max(), 40)

        # A record of other code would show pictures that belong to nothing.
        record["trace"][2]["load_n"] += 1.0e-9
        with self.assertRaisesRegex(ValueError, "c99-short.*another episode"):
            film.again(record, view=lambda env: lambda: None)


if __name__ == "__main__":
    unittest.main()
