"""Check the moving-front and fixed-boundary limits on the actual CPU kernel."""

import math
from unittest import TestCase
from scripts.research.drill_limit import gaussian, plane


class HalfSpace(TestCase):
    def test_non_eroding_moving_source(self):
        result = gaussian(6, 0.002)
        self.assertLess(result["max_relative"], 0.02)
        self.assertEqual(result["chips_j"], 0.0)
        self.assertLess(result["energy_relative"], 1.0e-6)

    def test_uniformly_shaved_face_and_heat_export(self):
        actual = plane(24, 0.002)
        self.assertLess(actual["profile_error"], 0.02)
        self.assertLess(actual["energy_relative"], 1.0e-6)
        self.assertGreater(actual["chips_j"] / actual["input_j"], 0.8)
        self.assertAlmostEqual(actual["speed_mm_s"] * actual["time_s"], 8.0)
        self.assertLess(
            abs(actual["last_layer_w_mm2"] / actual["flux_w_mm2"] - 1), 0.02
        )

    def test_moving_face_is_sampled_relative_to_the_new_boundary(self):
        a = plane(3, 0.002)
        b = plane(6, 0.002)
        self.assertTrue(math.isclose(a["thermal_length_mm"], b["thermal_length_mm"]))
        self.assertLess(b["profile_error"], a["profile_error"])
        self.assertEqual(a["profile"][0]["x_mm"], 1 / 6)
        self.assertEqual(b["profile"][0]["x_mm"], 1 / 12)

    def test_same_sensor_box_on_both_meshes(self):
        a, b = (gaussian(n, 0.002) for n in (3, 6))
        for m, n in zip(a["boxes"], b["boxes"], strict=True):
            self.assertEqual(m["exact_k"], n["exact_k"])
            self.assertEqual(m["z_mm"], n["z_mm"])
        self.assertLess(b["max_box_error_k"], a["max_box_error_k"])

    def test_independent_spatial_integral_tends_to_moving_point_solution(self):
        from scripts.research.drill_limit import average
        from drillbench.studio.thermal import HeatSource

        source = HeatSource(0.3, 0.68, 0.83, 2.0)
        expected = float(source.rise([0.2], 0.5, start=-0.5, stop=0.5)[0])
        small = average(source, -0.5, 0.2, 0.5, width=0.001)
        self.assertAlmostEqual(small / expected, 1.0, places=5)
