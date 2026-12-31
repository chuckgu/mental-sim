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

    def test_compare_the_observation_even_when_dark_counts_are_identical(self):
        import numpy as np

        a = np.zeros(run.field_view.VIEW_SHAPE, dtype=np.uint8)
        b = a.copy()
        # Empty outside the aperture is not a sensor measurement.
        b[0, 0, 1] = 255
        self.assertEqual(run.difference(a, b)["changed_cells"], 0)
        b[18, 18, 0] = 200
        self.assertEqual(
            run.field_view.dark_fraction(a), run.field_view.dark_fraction(b)
        )
        delta = run.difference(a, b)
        self.assertEqual(delta["changed_cells"], 1)
        self.assertEqual(delta["peak_byte"], 200)
        self.assertAlmostEqual(delta["mean_abs_rgb"][0], 200 / 540)

    def test_two_press_arms_differ_only_in_holding_pressure(self):
        import numpy as np
        from copy import deepcopy

        plans = run.variants()
        self.assertEqual([wax.hold_mmhg for wax in plans.values()], [40, 40, 60])
        a = np.zeros(run.field_view.VIEW_SHAPE, dtype=np.uint8)
        b = a.copy()
        b[18, 18] = 255
        arms = {}
        for name, wax in plans.items():
            rows = [dict(since_clamp_s=t / 10, vein_ml_min=1) for t in range(-3, 51)]
            for frame in rows:
                view = b if name == "hold60" and frame["since_clamp_s"] == 5 else a
                frame["view_digest"] = run.hashlib.sha256(view.tobytes()).hexdigest()
            arms[name] = dict(
                initial="a",
                trace=rows,
                pressed_ms=0 if name == "control" else 300,
                material=run.asdict(wax),
                views=dict(
                    before=run.field_view.pack(a),
                    after=run.field_view.pack(b if name == "hold60" else a),
                ),
            )
        report = run.matched(arms)
        self.assertEqual(
            report["differences"]["hold40_hold60"]["before"]["changed_cells"], 0
        )
        self.assertEqual(
            report["differences"]["hold40_hold60"]["after"]["changed_cells"], 1
        )
        self.assertNotIn("views", report["arms"]["control"])
        self.assertIn("views", arms["control"])
        for change in (
            dict(initial="other"),
            dict(pressed_ms=0),
            dict(material=arms["hold40"]["material"]),
            dict(views=arms["control"]["views"]),
        ):
            bad = deepcopy(arms)
            bad["hold60"].update(change)
            with self.assertRaises(ValueError):
                run.matched(bad)
        with self.assertRaises(ValueError):
            run.matched(dict(control=arms["control"], hold40=arms["hold40"]))

    def test_flush_stays_above_the_slot_and_returns_before_clamping(self):
        import math
        import numpy as np
        from drillbench.studio.current import OUTER
        from drillbench.studio.cannula import SPEED

        f, w, s, _ = run.fixture("cpu")
        y = f.box.xyz[1].ravel()
        self.assertLess((abs(y) < 1).sum() * f.box.pitch, 2 * OUTER)
        points = [run.mouth(ms) for ms in range(run.WASH_MS + 1)]
        self.assertEqual(points[0], points[-1])
        self.assertLessEqual(max(map(math.dist, points, points[1:])), SPEED / 1000)
        self.assertAlmostEqual(min(p[2] for p in points), f.box.pitch)
        self.assertEqual(len(points) - 1, 3000)
        self.assertEqual(run.RINSE.vacuum_mmhg, -20)
        self.assertEqual(run.RINSE.height_cm, run.OPEN.height_cm)
        for p in (points[0], points[1500]):
            f.geometry(None, run.replace(f.pose, mouth=p), sources=w)
            self.assertTrue(np.all(f.areas[3:7] > 0))
            self.assertTrue(w.lumen)
            self.assertEqual(f.open_fraction, 1)

    def test_wash_compares_with_the_same_start_and_last_four_observations(self):
        arms = [
            dict(since_clamp_s=t / 10, vein_ml_min=1, dark_cells=321)
            for t in range(-33, 51)
        ]
        arms[-1]["dark_cells"] = 322
        a = dict(initial="same", pressed_ms=0, trace=arms)
        b = dict(a, pressed_ms=300)
        self.assertEqual(run.compare(a, b, wash=True)["wash_s"], 3)
        with self.assertRaises(ValueError):
            run.compare(a, b)
        with self.assertRaises(ValueError):
            run.compare(a, dict(b, trace=arms[:5] + arms[6:]), wash=True)

    def test_only_washed_and_released_views_separate_the_two_seals_in_fixture(self):
        from pathlib import Path

        from scripts.research.occult_reconcile import area

        root = Path(__file__).resolve().parents[1] / "benchmarks"
        plain = json.loads((root / "wax-release.json").read_text())["arms"]
        study = json.loads((root / "wax-wash.json").read_text())
        arms = study["arms"]
        self.assertEqual(study["wash_s"], 3)
        self.assertEqual(study["clamped_s"], 5)
        self.assertEqual(
            {a["initial"] for a in (*plain.values(), *arms.values())},
            {plain["control"]["initial"]},
        )
        for name, arm in arms.items():
            with self.subTest(branch=name):
                old = plain[name]["trace"]
                trace = arm["trace"]
                self.assertEqual(
                    [r["view_digest"] for r in old[:4]],
                    [r["view_digest"] for r in trace[:4]],
                )
                self.assertEqual(
                    [r["since_clamp_s"] for r in trace],
                    [n / 10 for n in range(-33, 51)],
                )
                self.assertTrue(
                    all(
                        r["inlet_ml_min"] > 0 and r["suction_ml_min"] > 0
                        for r in trace
                        if -3 < r["since_clamp_s"] <= 0
                    )
                )
                self.assertTrue(
                    all(
                        r["inlet_ml_min"] == r["suction_ml_min"] == 0
                        for r in trace
                        if r["since_clamp_s"] > 0
                    )
                )
                self.assertEqual(area([r["dark_cells"] for r in old[-4:]]), "bleeding")
                label = area([r["dark_cells"] for r in trace[-4:]])
                self.assertEqual(label, "dry" if name == "hold60" else "bleeding")
                self.assertEqual(label == "dry", trace[-1]["latent_ml_min"] <= 0.1)
                self.assertLess(
                    max(arm["peak_flux_relative"], arm["blood_relative"]), 1e-6
                )
        pair = study["differences"]["hold40_hold60"]
        self.assertEqual(pair["before"]["changed_cells"], 0)
        self.assertEqual(pair["after"]["changed_cells"], 538)
        self.assertEqual(arms["hold40"]["first_break_s"], 0.567)
        self.assertIsNone(arms["hold60"]["first_break_s"])
