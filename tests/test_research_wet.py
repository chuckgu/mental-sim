"""The wet task must leave the archived M1 schedule and the source interface intact."""

import unittest

import numpy as np

from drillbench.studio.cut import ENGINE, TASK
from drillbench.studio.lamina import Experiment
from drillbench.studio.sweep import path
from drillbench.studio import wet


class WetPath(unittest.TestCase):
    def test_only_last_entry_differs(self):
        self.assertNotEqual(wet.ENGINE, ENGINE)
        self.assertNotEqual(wet.TASK, TASK)
        for width in (3.0, 0.0):
            case = Experiment(width=width)
            old, new = list(path(case)), list(wet.route(case))
            self.assertEqual(len(old), len(new))
            changed = [(a, b) for a, b in zip(old, new) if a != b]
            self.assertEqual(len(changed), 1)
            a, b = changed[0]
            self.assertEqual(a, (8, "layer", 2, -0.75, 1.0))
            self.assertEqual(b, (8, "layer", 2, -0.85, 1.0))

    def test_emissions_and_geometry_are_synchronous(self):
        # A short, low-resolution case still tests each accepted substep.
        tape = wet.record(Experiment(width=0, increment=1), h=0.5)
        r = tape.trial
        self.assertEqual(r.summary["emissions"], "drillbench.cut/2")
        self.assertEqual(tape.ends.size, len(r.samples))
        self.assertEqual(len(tape.cells), tape.ends[-1])
        self.assertEqual(np.unique(tape.cells).size, len(tape.cells))
        for f in r.frames:
            current = tape.solid(f.tick)
            np.testing.assert_array_equal(current, f.field >= 0.5)
        self.assertGreater(r.summary["mineral_mm3"], 0.0)
        self.assertGreater(r.summary["marrow_mm3"], 0.0)
        self.assertAlmostEqual(r.summary["elapsed_s"], 6.4, places=6)
        with self.assertRaises(ValueError):
            tape.solid(-1)
