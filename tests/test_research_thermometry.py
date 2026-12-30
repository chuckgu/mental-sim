"""Numbers used by the heat solver are SI coefficients at millimetre resolution."""

from unittest import TestCase
import math
import numpy as np
from drillbench.studio.thermometry import (
    Tissue,
    PROPERTIES,
    kinetic,
    neural,
    convection,
    Electrode,
    R_GAS,
)


class PhysicalUnits(TestCase):
    def test_rounded_ligament_and_water_use_cubic_millimetres(self):
        lig = PROPERTIES[Tissue.LIGAMENT]
        self.assertEqual(
            (lig.conductivity, lig.heat_capacity, lig.density), (0.47, 3432, 1142)
        )
        self.assertAlmostEqual(lig.capacity_j_mm3_k, 0.003919344)
        self.assertAlmostEqual(lig.diffusivity_mm2_s, 0.47e6 / (1142 * 3432))
        self.assertAlmostEqual(PROPERTIES[Tissue.WATER].capacity_j_mm3_k, 994 * 4178e-9)
        self.assertEqual(len(PROPERTIES), 9)
        self.assertNotIn(Tissue.VOID, PROPERTIES)

    def test_thirty_seconds_is_not_the_coagulation_time_at_seventy(self):
        target = np.array([300.29, 50.766, 3.809, 0.71145, 0.01261])
        t = np.array([66.0, 70.0, 76.0, 80.0, 90.0])
        np.testing.assert_allclose(1 / kinetic(t), target, rtol=0.001)
        self.assertAlmostEqual(
            kinetic(70.0), 5.6e63 * math.exp(-430000 / (R_GAS * 343.15)), places=12
        )

    def test_nerve_fit_is_separate_from_arterial_damage(self):
        t = np.array([50.0, 55.0, 60.0, 65.0])
        np.testing.assert_allclose(
            1 / neural(t), [277.5, 74.46, 20.8, 6.03], rtol=0.002
        )
        self.assertLess(300 * neural(45), 1.0)
        for value in [-1.0, 310.15, float("nan")]:
            for rate in [kinetic, neural]:
                with self.assertRaises(ValueError):
                    rate(value)

    def test_velocity_uses_si_reynolds_and_face_distance(self):
        self.assertAlmostEqual(convection(0.0, 1 / 3, 3.0), 3600.0)
        self.assertAlmostEqual(convection(0.0, 1 / 6, 3.0), 7200.0)
        theo = (
            0.6
            * 0.664
            * math.sqrt(1005 * 0.8 * 0.003 / 0.001)
            * (0.001 * 4178 / 0.6) ** (1 / 3)
            / 0.003
        )
        self.assertAlmostEqual(convection(800.0, 1 / 3, 3.0), theo)
        self.assertAlmostEqual(convection(-800.0, 1 / 3, 3.0), theo)
        with self.assertRaises(ValueError):
            convection(100.0, 0.0, 3.0)

    def test_instrument_power_is_partitioned_once(self):
        x = Electrode()
        self.assertEqual(x.split(20.0), (7.0, 13.0))
        self.assertEqual(x.split(0.0), (0.0, 0.0))
        for a in [0.2, 0.35, 0.5]:
            self.assertEqual(sum(Electrode(share=a).split(40)), 40.0)
        for bad in [
            dict(radius_mm=0),
            dict(share=-1),
            dict(share=1.1),
            dict(penetration_mm=0),
        ]:
            with self.assertRaises(ValueError):
                Electrode(**bad)
        with self.assertRaises(ValueError):
            x.split(-1.0)
