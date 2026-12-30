"""Agreement of physical water grids with the same tissue and pressure record."""

from unittest import TestCase
from unittest.mock import patch as mock_patch
from types import SimpleNamespace
from math import hypot

from drillbench.studio.flex_window import Window
from drillbench.studio.patch_pressure import Patch
from scripts.research.wet_measure import Measure, record


class AreaLedger(TestCase):
    def setUp(self):
        self.window = Window(6.0, "ligament")
        self.surface = Patch(self.window.body.skin.faces, (0.4, 0.5))
        self.meter = Measure()

    def stage(self, drop):
        state = SimpleNamespace(
            x=self.window.body.rest - [0.0, 0.0, drop], extra_mm3=drop * 9
        )
        self.meter(self.window, self.surface, state, drop)
        return self.meter.rows[drop]

    def test_signed_occupied_volume_and_side_faces_at_both_resolutions(self):
        for amount in (0.017, -0.014):
            row = self.stage(amount)
            self.assertEqual(set(row), {"3", "6"})
            for g in row.values():
                self.assertGreater(g["partial"], 0)
                self.assertAlmostEqual(g["outside_mm3"], 0.0, 11)
                self.assertLess(g["residual_mm2"], 1.0e-10)
                self.assertLess(g["shared_mm2"], 1.0e-10)
        with self.assertRaises(ValueError):
            self.stage(0.017)

    def test_displacement_outside_window_is_charged_separately(self):
        row = self.stage(5.0)
        # At this eccentric patch the vertical projection is 9 mm², but
        # pressure also has lateral components on the sloping ligament.
        ref = self.surface.integrate(self.window.body.rest).gradient.sum(0)
        self.assertAlmostEqual(ref[2], 9.0, 11)
        self.assertGreater(hypot(*ref), 9.0)
        for g in row.values():
            self.assertGreater(g["outside_mm3"], 0.0)
            self.assertAlmostEqual(g["residual_mm2"], hypot(*ref), 11)
            self.assertEqual(g["partial"], 0)

    def test_original_failures_retained_and_modified_stages_refused(self):
        before = dict(case={}, rows=[dict(issue="Failed solve", pressure_mmhg=1.0)])
        with mock_patch("scripts.research.wet_measure.series", return_value=before):
            saved = record(None, before)["rows"][0]
            self.assertIsNone(saved["grid"])
            self.assertEqual(saved["issue"], "Failed solve")
            with self.assertRaises(RuntimeError):
                record(None, dict(before, case=dict(kpa=23.0)))
        invented = dict(case={}, rows=[dict(issue=None, pressure_mmhg=1.0)])
        with mock_patch("scripts.research.wet_measure.series", return_value=invented):
            with self.assertRaises(ValueError):
                record(None, invented)
