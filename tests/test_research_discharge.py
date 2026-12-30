"""The wet source is resolved geometrically, independent of the carrier pitch."""

import unittest
import numpy as np

from drillbench.studio.current import Chamber, SHAFT
from drillbench.studio.lamina import TOP
from drillbench.studio.capacity import subdivide
from drillbench.studio.outlet import outlets, discharge, opening_ticks
from drillbench.studio.cloud import release
from scripts.research.crowding import issued


class FluteExit(unittest.TestCase):
    def test_identical_wide_outlets_clear_the_cut_and_burr_on_three_grids(self):
        from drillbench.studio.wet import record, Experiment

        tape = record(Experiment(width=0.0), capture=False)
        s = tape.trial.samples
        g = tape.trial.world.grid
        raw = release(tape.trial)
        start = outlets(tape, raw)
        expected = subdivide(start, 1 / 3)
        first = None
        gates = opening_ticks(tape)
        for n in (3, 6, 9):
            box = Chamber(1 / n)
            d = discharge(tape, subdivide(start, box.pitch), 0.65)
            for k in (
                "time_s",
                "velocity_mm_s",
                "phase",
                "volume_mm3",
                "diameter_mm",
                "density",
            ):
                np.testing.assert_array_equal(getattr(d, k), getattr(expected, k))
            if first is not None:
                np.testing.assert_array_equal(d.position_mm, first)
            first = d.position_mm
            ticks = np.searchsorted(s["time_s"], d.time_s)
            c = box.lower + box.pitch * (
                np.floor((first - box.lower) / box.pitch) + 0.5
            )
            v = c - (s["tip_mm"][ticks] - TOP)
            self.assertGreaterEqual(np.linalg.norm(v, axis=1).min(), g.mill.radius)
            self.assertGreaterEqual(
                np.linalg.norm(v[v[:, 2] > 0, :2], axis=1).min(), SHAFT
            )
            indices = (
                np.floor((c + TOP - g.lo) / g.h + 0.5)
                .astype(int)
                .clip(0, np.array(g.shape) - 1)
            )
            self.assertTrue(np.all(gates[tuple(indices.T)] <= ticks + 1))
            if n == 6:
                self.assertLess(
                    issued(d, box, 0.6)["excess_share"],
                    issued(expected, box, 0.6)["excess_share"],
                )
        self.assertIs(discharge(tape, start, 0.0), start)

    def test_invalid_configuration(self):
        from drillbench.studio.bath import Resolution

        for x in (-0.25, float("inf"), True, 2.2):
            with self.assertRaises(ValueError):
                Resolution(outlet_mm=x)
        with self.assertRaises(ValueError):
            Resolution(outlet_mm=0.65, inertia=False)
