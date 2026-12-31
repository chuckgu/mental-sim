"""Resolution is checked only on development conditions. No new evaluation arms."""

import unittest
import numpy as np


class Pitch(unittest.TestCase):
    def test_exact_eight_development_pairs_and_original_grid_preserved(self):
        from scripts.research.breakthrough_pitch import pairs, refine

        wanted = {
            (c, k, p) for c in ("p05.2", "p08.2") for k in (5.0, 9.27) for p in (0, 4)
        }
        jobs = pairs()
        self.assertEqual(len(jobs), 8)
        self.assertEqual({(j.case, j.k, j.phase) for j in jobs}, wanted)
        for j in jobs:
            finer = refine(j)
            self.assertEqual((j.grid, finer.grid), (3, 4))
            self.assertEqual((finer.size, finer.dt, finer.delay), (1.1, 0.002, None))

    def test_reject_test_specimens_and_unpaired_conditions(self):
        from scripts.research.breath_study import Job
        from scripts.research.breakthrough_pitch import refine

        for j in (Job("p01.2", 1.1, 0, 5.0), Job("p08.2", 0.65, 0, 5.0)):
            with self.assertRaises(ValueError):
                refine(j)

    def test_match_axial_noise_to_the_packet_clock_not_the_sample_clock(self):
        from scripts.research.breakthrough_pitch import wall

        a = np.zeros((100, 7))
        for n in range(2):
            noise = np.random.default_rng((27, 100000 * (n + 1))).normal(
                0, 0.05, (50, 3)
            )
            a[50 * n : 50 * n + 50, 5] = 1.4 + noise[:, 2]
        a[:, 6] = 17
        a[50:, 5] -= 0.25
        a[50:, 6] += 3
        original = a.copy()
        step = wall(a, 0.1, 27)
        self.assertAlmostEqual(step["before_n"], 1.4)
        self.assertAlmostEqual(step["after_n"], 1.15)
        self.assertEqual(step["before_w"], 17)
        self.assertEqual(step["after_w"], 20)
        self.assertEqual(step["offset_us"], 0)
        later = wall(a, 0.100125, 27)
        self.assertEqual(later["offset_us"], 1875)
        self.assertAlmostEqual(later["before_n"], 1.275)
        self.assertIsNone(wall(a, None, 27))
        with self.assertRaises(ValueError):
            wall(a, 0.2, 27)
        np.testing.assert_array_equal(a, original)

    def test_real_machine_at_one_quarter_without_replacing_breath_experiment(self):
        from scripts.research.breakthrough_pitch import pairs, refine
        from scripts.research.breath_study import ArmRun

        a = ArmRun(refine(pairs()[0]))
        self.assertEqual(a.machine.world.grid.h, 0.25)
        self.assertEqual(a.observe().arm.shape, (50, 8))
