import unittest
import numpy as np


class DevelopmentOnly(unittest.TestCase):
    def test_window_delta_is_taken_between_the_two_means_not_endpoint_extremes(self):
        from scripts.research.breakthrough_calibration import summarize_wall

        r = dict(
            axial_n=[1.4] * 15 + [1.1, 1.5] + [1.3] * 13,
            power_w=[10] * 15 + [14, 12] + [11] * 13,
        )
        result = summarize_wall([r, None, r])
        self.assertEqual(result["openings"], 2)
        self.assertAlmostEqual(result["ms2"]["delta_n"], -0.3)
        self.assertAlmostEqual(result["ms4"]["delta_n"], -0.1)
        self.assertAlmostEqual(result["ms4"]["delta_w"], 3.0)
        self.assertAlmostEqual(result["ms10"]["score_w"], 2.8)
        self.assertEqual(result["ms4"]["both"], 2)

    def test_bookkeeping_when_a_grid_lacks_an_opening(self):
        from scripts.research.breakthrough_calibration import summarize_wall

        a = summarize_wall([None])
        self.assertEqual(a["openings"], 0)
        self.assertIsNone(a["ms4"]["delta_n"])
        self.assertIsNone(a["ms4"]["delta_w"])

    def test_a_window_threshold_is_not_published_if_it_never_detects_before_contact(
        self,
    ):
        from scripts.research.breakthrough_calibration import diagnostic

        self.assertIsNone(diagnostic("pair10", np.zeros((400, 4)), 150))
        trials = np.zeros((400, 4), int)
        trials[0, :] = [40, 60, 16, 6000]
        trials[1, :] = [39, 60, 15, 2000]
        raw = diagnostic("pair10", trials, 150)
        self.assertEqual(raw["threshold"], 0.1)
        self.assertEqual(raw["timely"], 39)
        self.assertEqual(raw["false"], 15)
