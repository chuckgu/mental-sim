"""Known thicknesses sampled at the same orientation as a measured window."""

import unittest
import numpy as np
from drillbench.studio.laminar_window import axis_frame, metrics, uncertainty
from scripts.research.laminar_reference import span, raster


class Reference(unittest.TestCase):
    def test_capsule_width_in_a_given_direction(self):
        self.assertAlmostEqual(span((0.0, 0.0)), 0)
        self.assertAlmostEqual(span((0.0, 1.0)), 6.3)
        self.assertAlmostEqual(span((-2.0, 0.0)), 6.6)
        self.assertAlmostEqual(span((-0.3, -0.4)), 1.65 + 1.2)

    def test_aligned_slab_is_parallel_under_every_subvoxel_phase(self):
        for phase in (0, 0.25, 0.5, 0.75):
            s = raster(
                np.eye(3),
                np.array([0.0, 0.0, 0.13]),
                [4.2, -4.8],
                np.zeros((2, 2)),
                phase,
            )
            self.assertAlmostEqual(metrics(s)["range_mm"], 0.0, places=5)
            self.assertAlmostEqual(metrics(s)["center_mm"], 9.0, places=4)

    def test_rounding_a_slanted_parallel_slab_can_create_a_false_wedge(self):
        # One synthetic voxel is 3 x 1 x 1 mm.
        a = axis_frame(1).T @ np.diag([3.0, 1.0, 1.0])
        slopes = np.array([[-0.45, 0.22]] * 2)
        s = raster(a, np.array([0.33, 0.2, 0.6]), [4.0, -4.0], slopes, 0.0)
        observed = metrics(s)
        self.assertGreater(observed["range_mm"], 0.02)
        bound = uncertainty(s, a)
        self.assertAlmostEqual(bound["min_range_mm"], 0.0, places=5)
        self.assertLessEqual(bound["min_inner_span_mm"], span(slopes[1]) + 0.01)

    def test_phase_is_unchanged_by_integer_shift_in_voxel_coordinates(self):
        a = axis_frame(-1).T @ np.diag([2.0, 1.0, 1.0])
        kwargs = dict(
            intercepts=(4.0, -4.0), slopes=[[0.3, 0.15], [0.12, 0.06]], phase=0.25
        )
        t = np.array([0.2, 0.9, 0.6])
        s = raster(a, t, **kwargs)
        u = raster(a, t + [123, -77, 19], **kwargs)
        for field in ("inner", "outer"):
            np.testing.assert_allclose(getattr(s, field), getattr(u, field), atol=1e-5)
