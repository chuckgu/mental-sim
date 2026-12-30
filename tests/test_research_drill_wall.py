"""Insulated underside with a prescribed temperature bath on the cut face."""

from unittest import TestCase
import math
import numpy as np
from drillbench.studio.drill_heat import Domain, Spec, Bath


class PartialFace(TestCase):
    def test_first_wall_flux_does_not_cool_the_cell_hidden_by_a_thin_layer(self):
        # Full lower cell. Upper cell is still half present over the full area.
        h, k, c, d, dt = 0.03, 0.00032, 0.00250, 1 / 3, 0.0001
        s = Spec(bath=Bath(h * 1e6, 0.0, 0.0), other_to_water=0.0, free_water=0.0)
        a = Domain.uniform((1, 1, 2), d, capacity=c, conductivity=k, spec=s)
        a.left[0, 0, 1] = 0.5
        a.cool(dt, dt)
        expected = 25.0 + 12 * math.exp(-dt / (c * 0.5 * d * (1 / h + 0.25 * d / k)))
        self.assertEqual(a.t[0, 0, 0], 37.0)
        self.assertAlmostEqual(a.t[0, 0, 1], expected, 12)
        self.assertAlmostEqual(
            a.ledger()["to_air_j"], (37.0 - expected) * c * 0.5 * d**3, 13
        )

    def test_vanishing_outer_volume_moves_the_boundary_inward(self):
        s = Spec(bath=Bath(10000.0, 0.0, 0.0), other_to_water=0.0, free_water=0.0)
        b = Domain.uniform(
            (1, 1, 3), 1 / 3, capacity=0.00250, conductivity=0.00032, spec=s
        )
        b.left[0, 0, 2] = 0.0
        b.cool(0.001, 0.001)
        self.assertEqual(b.t[0, 0, 0], 37.0)
        self.assertLess(b.t[0, 0, 1], 37.0)
        self.assertEqual(b.t[0, 0, 2], 37.0)

    def test_newton_cooling_of_an_insulated_slab(self):
        from scripts.research.drill_wall import slab

        fine = slab(6, 0.5, 30000.0, 0.002)
        coarse = slab(3, 0.5, 30000.0, 0.002)
        self.assertLess(fine["max_face_error_c"], 0.4)
        self.assertLess(coarse["max_face_error_c"], 1.0)
        self.assertLess(fine["max_face_error_c"], coarse["max_face_error_c"])
        self.assertLess(coarse["energy_relative"], 1.0e-6)

    def test_large_biot_tends_to_a_prescribed_temperature(self):
        from scripts.research.drill_wall import solution
        from drillbench.studio.thermometry import PROPERTIES, Tissue

        alpha = PROPERTIES[Tissue.CORTICAL].diffusivity_mm2_s
        t = np.array([1.0, 3.0, 6.0])
        surface, _ = solution(1.0, 1 / 3, 1.0e12, t)
        exact = 25 + 12 * sum(
            4
            * (-1) ** k
            / ((2 * k + 1) * math.pi)
            * np.exp(-alpha * t * ((2 * k + 1) * math.pi / 2) ** 2)
            for k in range(80)
        )
        np.testing.assert_allclose(surface, exact, rtol=1.0e-8)
