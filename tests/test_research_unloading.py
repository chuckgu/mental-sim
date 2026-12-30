"""Independent end-of-run audit of the pressure, exposure and release rate."""

from copy import deepcopy
from dataclasses import asdict
from unittest import TestCase

from drillbench.studio.wound import Lesion
from scripts.research.unloading import at_release, sight


def sample(p=30.0, q=0.0, area=61.0, opened=True):
    return dict(pressure_mmhg=p, blood_ml_min=q, wall_mm2=area, vein_open=opened)


class Unloading(TestCase):
    def test_zero_in_the_record_does_not_imply_zero_at_release(self):
        for p, expected in ((8.3, 0.88063), (28.0, 2.9708), (49.1, 5.20951)):
            with self.subTest(source=p):
                rows = [sample(0.0, expected), sample(p)]
                report = at_release(asdict(Lesion(p)), rows)
                self.assertEqual(report["end_ml_min"], 0.0)
                self.assertAlmostEqual(report["latent_bleed_ml_min"], expected)
                self.assertTrue(report["pressure_suppressed"])

    def test_end_exposure_including_stopped_attempts(self):
        source = asdict(Lesion(28.0))
        rows = [sample(), sample(area=17.0, opened=False)]
        self.assertAlmostEqual(at_release(source, rows)["latent_bleed_ml_min"], 0.0476)
        self.assertEqual(
            at_release(source, [sample(area=0, opened=False)])["latent_bleed_ml_min"],
            0.0,
        )
        self.assertFalse(
            at_release(source, [sample(25.0, 0.3183)])["pressure_suppressed"]
        )

    def test_dry_wall_control_and_inconsistent_measurements(self):
        source = asdict(Lesion(8.3, k=3e-5, vein=False))
        x = at_release(source, [sample(opened=False)])
        self.assertAlmostEqual(x["latent_bleed_ml_min"], 0.015189)
        for rows in (
            [],
            [sample()],
            [sample(area=-0.1, opened=False)],
            [sample(4.0, 0.0, opened=False), sample(opened=False)],
        ):
            with self.assertRaises(ValueError):
                at_release(source, rows)


class JointAperture(TestCase):
    @staticmethod
    def example():
        # The interrupted sample admits three of four reference rays.
        from drillbench.studio.blood_optics import channels
        from drillbench.studio.bleed import interval
        import numpy as np

        field = asdict(channels(np.zeros(4), np.zeros(4), 4))
        floor = asdict(
            channels(np.array([0.0, 1.0, 2.0]), np.array([0.01, 0.0, 0.12]), 4)
        )
        rows = []
        for n in range(10):
            v = floor if n == 5 else field if n else None
            total = 4 if n else 0
            rows.append(
                dict(
                    time_s=n / 10,
                    field=deepcopy(field),
                    field_q1=deepcopy(field),
                    floor=deepcopy(v),
                    floor_q1=deepcopy(v),
                    floor_rays=total,
                    open_rays=3 if n == 5 else total,
                )
            )
        times = [r["time_s"] for r in rows]
        t = interval(
            times, [None] + [r["floor"]["combined"][1] for r in rows[1:]], 0.1, 0.2
        )
        s = dict(
            off_s=0.1,
            cleared_s=0.2,
            failure=None,
            combined_recovery_s=t,
            combined_q1_recovery_s=t,
        )
        return s, rows

    def test_continuous_run_is_time_between_samples_after_clearance(self):
        s, rows = self.example()
        x = sight(s, rows)
        self.assertEqual(x["field_rgb"], rows[-1]["field"])
        self.assertEqual(x["floor_rgb"], rows[-1]["floor"])
        self.assertAlmostEqual(x["longest_s"], 0.3)
        self.assertEqual(x["clear_samples"], 7)
        self.assertEqual((x["open_rays"], x["floor_rays"]), (4, 4))
        s.update(combined_q1_recovery_s=None, combined_recovery_s=None)
        self.assertAlmostEqual(sight(s, rows[:-1])["longest_s"], 0.2)
        with self.assertRaises(ValueError):
            sight(s, rows)

    def test_hidden_floor_is_missing_and_failure_does_not_earn_recovery(self):
        s, rows = self.example()
        s.update(
            combined_q1_recovery_s=None,
            combined_recovery_s=None,
            failure="tool_collision",
        )
        self.assertAlmostEqual(sight(s, rows)["longest_s"], 0.3)
        s.update(cleared_s=None)
        x = sight(s, rows[:1])
        self.assertIsNone(x["floor_rgb"])
        self.assertIsNone(x["longest_s"])

    def test_optical_components_must_share_the_same_open_rays(self):
        for key, change in (
            ("field", [1.0, 0.85, 0.75]),
            ("floor", [0.5, 0.5, 0.5]),
            ("floor_q1", [0.5, 0.5, 0.5]),
            ("field_q1", [1.0, 1.0]),
        ):
            s, rows = self.example()
            rows[5][key]["combined"] = change
            with self.subTest(key=key), self.assertRaises(ValueError):
                sight(s, rows)
        s, rows = self.example()
        rows[5]["open_rays"] = 1
        with self.assertRaises(ValueError):
            sight(s, rows)
