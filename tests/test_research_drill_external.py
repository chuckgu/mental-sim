"""Paper comparisons use separate sensors on the same synthetic drive records."""

from dataclasses import asdict
from unittest import TestCase
import numpy as np

from drillbench.studio.drill_heat import Domain
from drillbench.studio.drill_source import Passage
from scripts.research import drill_external as study


def history():
    p = Passage((3, 3, 18), 1 / 3)
    for j in range(18):
        p.add(0.002, np.array([18 * 4 + 17 - j]), np.array([1.0]), np.array([0.01]))
    return p.finish(np.full(p.shape, 2), {})


class Comparators(TestCase):
    def test_envelopes_do_not_fit_a_paper_or_mix_readouts(self):
        arms = study.design(6100.0)
        self.assertEqual(len(arms), 24)
        for site, tool, q, spec in arms:
            self.assertEqual(spec.initial_c, spec.bath.inlet_c)
            self.assertEqual(spec.other_to_water, float(q > 0))
            self.assertEqual(spec.bath.surface_w_m2k, 6100.0 if q else 10.0)
            self.assertEqual(spec.bath.flow_ml_min, q)
            if site == "under":
                self.assertEqual(spec.initial_c, 23.0)
                self.assertIn(q, (0, 3, 9))
            else:
                self.assertEqual((site, tool), ("top", "fluted"))
                self.assertEqual(spec.initial_c, 22.0)
                self.assertIn(q, (0, 150))
        for key in {(s, t, q) for s, t, q, _ in arms}:
            self.assertEqual(
                [c.bone for s, t, q, c in arms if (s, t, q) == key], [0.05, 0.15, 0.30]
            )

    def test_center_probe_at_depth_from_original_face(self):
        d = Domain.from_layers(history().layers, 1 / 3, study.design(1000.0)[0][-1])
        d.t[1, 1, 11:13] = [34.0, 42.0]
        d.left[1, 1, -3:] = 0
        self.assertEqual(study.probe(d), 38.0)
        d.left[1, 1, 12] = 0.9
        with self.assertRaises(ValueError):
            study.probe(d)

    def test_stop_sensor_uses_current_value_before_cooling(self):
        tape = history()
        cfg = study.design(6600.0)[0][-1]
        r = study.underside(tape, cfg, 18, True)
        self.assertEqual(r["opened"], True)
        self.assertAlmostEqual(r["end_s"], 0.036)
        self.assertEqual(r["every_10_s_c"], [])
        self.assertAlmostEqual(r["ledger"]["input_j"], 0.18)
        self.assertEqual(len(r["depths"]), 3)
        for event, reading in zip(tape.stops, r["depths"], strict=True):
            d = Domain.from_layers(tape.layers, 1 / 3, cfg)
            sample = d.advance(tape, 0, event.index + 1, event.fraction)[-1]
            self.assertAlmostEqual(reading["lower_c"], sample[0], places=10)
            self.assertEqual(reading["target_mm"], event.target_mm)
            self.assertEqual(reading["time_s"], event.time_s)
        with self.assertRaises(ValueError):
            study.underside(tape, cfg, 18, False)
        with self.assertRaises(ValueError):
            study.underside(tape, cfg, 16, False)

    def test_shallow_pass_ignores_later_work(self):
        tape = history()
        cfg = study.design(6600.0)[-1][-1]
        r = study.top(tape, cfg, 2)
        self.assertAlmostEqual(r["ledger"]["input_j"], 0.02)
        self.assertEqual(r["end_s"], 0.004)
        self.assertEqual(r["rise_c"], r["outer_peak_c"] - cfg.initial_c)
        self.assertGreater(r["outer_peak_c"], r["probe_end_c"])
        self.assertLess(abs(r["ledger"]["error_j"]), 1e-10)
        original = asdict(cfg)
        tape.heat[2:] = 0.06
        self.assertEqual(r, study.top(tape, cfg, 2))
        self.assertEqual(original, asdict(cfg))

    def test_slow_imager_can_miss_brief_peak(self):
        self.assertEqual(
            study.cadence([0.001, 2, 4, 4, 3, 9], [9, 15, 31, 18, 20, 34]), [18.0, 34.0]
        )
        self.assertEqual(
            study.cadence([2, 8, 10.0 - 1e-13], [10, 20, 22]), [20.0, 22.0]
        )
