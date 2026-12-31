"""Pair integrity and time alignment for the single mechanical release trial."""

import json
import unittest

from scripts.research import wax_release as run


class MatchedCondition(unittest.TestCase):
    def test_match_includes_fluid_pressure_blood_and_optical_baseline(self):
        f, w, _, tip = run.fixture("cpu")
        b = run.Blood(f)
        p = run.optics(b)
        flow = f.drive(run.OPEN, w.model)
        b.advance(flow.dt_s)
        row = run.sample(-run.PULSE_MS, w, b, p, flow)
        json.dumps(row, allow_nan=False)
        self.assertGreater(row["vein_ml_min"], 0)
        self.assertEqual(row["film_mm3"], 0)
        self.assertTrue(0 <= row["dark_cells"] <= 540)
        self.assertAlmostEqual(tip.center(f.box)[0], 1.5)
        key = run.fingerprint(f, b)
        f.pressure += 0.01
        self.assertNotEqual(run.fingerprint(f, b), key)

    def test_different_starts_or_incomplete_observation_cannot_be_paired(self):
        rows = [dict(since_clamp_s=t / 10, vein_ml_min=1) for t in range(-3, 51)]
        a = dict(initial="a", trace=rows, pressed_ms=0)
        b = dict(a, pressed_ms=300)
        self.assertEqual(run.compare(a, b)["clamped_s"], 5)
        for change in (
            dict(initial="b"),
            dict(pressed_ms=0),
            dict(trace=rows[:-1]),
            dict(trace=[dict(rows[0], vein_ml_min=2), *rows[1:]]),
        ):
            with self.assertRaises(ValueError):
                run.compare(a, dict(b, **change))
        rows[0]["vein_ml_min"] = 0
        with self.assertRaises(ValueError):
            run.compare(a, b)
