"""Independent end-of-run audit of the pressure, exposure and release rate."""

from dataclasses import asdict
from unittest import TestCase

from drillbench.studio.wound import Lesion
from scripts.research.unloading import at_release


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
