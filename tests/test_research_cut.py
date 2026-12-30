"""Independent checks of the M1 removal and debris contract."""

import math
import unittest
from dataclasses import replace

import numpy as np

from drillbench.studio.cut import Layer, Mechanism, PARCEL, empty_step


class TransferContract(unittest.TestCase):
    def step(self):
        bins = np.zeros(2, dtype=PARCEL)
        bins["position_mm"][:] = [0, 0, 1]
        bins["velocity_mm_s"][:] = [0, 20, 0]
        bins["diameter_mm"][:] = [0.04, 0.3]
        bins["volume_mm3"][:] = [0.002, 0.015]
        bins["layer"][:] = [Layer.CORTEX, Layer.TRANSITION]
        bins["mode"][:] = [Mechanism.ABRASION, Mechanism.CHIP]
        dt = 0.002
        torque = 1e-3
        power = math.tau * torque * 60000 / 60
        return replace(
            empty_step(dt, dt),
            rpm=60000,
            velocity_mm_s=(0, 0, -1),
            force_n=(0, 0, 2),
            torque_nm=torque,
            moment_nm=(0, 0, -torque),
            chip_um=2,
            removed_mm3=0.017,
            parcels=bins,
            fracture_j=power * dt * 0.3,
            heat_j=power * dt * 0.7 - 0.5 * 2000 * 0.017e-9 * 0.020**2,
            elastic_delta_j=2e-3 * dt,
        )

    def test_mechanical_power_and_continuity(self):
        step = self.step()
        step.validate()
        self.assertAlmostEqual(step.feed_j, 4e-6)
        self.assertAlmostEqual(step.drive_j, 2 * math.pi * 0.002)
        self.assertAlmostEqual(step.rate_mm3_s, 8.5)
        self.assertAlmostEqual(step.emitted_mm3, 0.017)
        self.assertAlmostEqual(step.residual_j, 0)
        self.assertFalse(step.parcels.flags.writeable)
        empty_step(0.004, 0.002).validate()

    def test_no_silent_loss_or_bad_inputs(self):
        step = self.step()
        for changes in (
            dict(rpm=-1),
            dict(chip_um=np.nan),
            dict(dt_s=0),
            dict(heat_j=1),
            dict(removed_mm3=0.002),
            dict(velocity_mm_s=(0, 0, np.inf)),
            dict(torque_nm=-0.1),
            dict(moment_nm=(0, 0, 0)),
            dict(parcels=np.ones(2)),
            dict(removed_mm3=0.0),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(step, **changes).validate()
        for field, bad in (
            ("mode", 254),
            ("layer", 250),
            ("volume_mm3", -1),
            ("diameter_mm", 0),
            ("position_mm", np.nan),
        ):
            data = step.parcels.copy()
            data[field][0] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(step, parcels=data).validate()
