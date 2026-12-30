"""A stopped inlet preserves the liquid and all previously exported heat."""

from dataclasses import replace
from unittest import TestCase
import numpy as np
from tests.test_research_drill_series import toy_record, film_data
from scripts.research import drill_interruption as test, drill_series as study


class Interruption(TestCase):
    def test_gate_is_after_the_entire_first_crossing_tick(self):
        t = toy_record()
        c = study.base("fluted", "flow")
        cfg = study.prescribe(c, film_data())
        base = study.solve(t, c, cfg)
        row = test.run(t, c, cfg, base)
        self.assertEqual(row["branches"][0], base[0])
        self.assertEqual(row["cutoff_s"], float(t.dt[: t.stops[0].index + 1].sum()))
        self.assertGreater(row["before"]["effluent_j"], 0.0)
        for r, original in zip(row["branches"][1:], base[1:], strict=True):
            self.assertAlmostEqual(r["stop"]["input_j"], original["stop"]["input_j"])
            for key in ("stop", "end"):
                self.assertEqual(r[key]["effluent_j"], row["before"]["effluent_j"])
                self.assertAlmostEqual(r[key]["error_j"], 0.0, places=11)
                self.assertGreater(r[key]["bulk_c"], original[key]["bulk_c"])

    def test_same_state_across_the_gate(self):
        tape = toy_record()
        cfg = study.prescribe(study.base("fluted", "flow"), film_data())
        w = test.Interrupted.from_layers(tape.layers, 1 / 3, cfg)
        w.gate = 6
        ref = study.dh.Domain.from_layers(tape.layers, 1 / 3, cfg)
        a = w.advance(tape, 0, 9, 0.3)
        b = ref.advance(tape, 0, 6)
        prior = ref.ledger()["effluent_j"]
        self.assertGreater(prior, 0)
        ref.spec = replace(cfg, bath=replace(cfg.bath, flow_ml_min=0.0))
        e = ref.advance(tape, 6, 9, 0.3)
        np.testing.assert_array_equal(a, np.vstack([b, e]))
        np.testing.assert_array_equal(w.t, ref.t)
        self.assertEqual(w.ledger(), ref.ledger())
        self.assertEqual(w.ledger()["effluent_j"], prior)

    def test_wrong_baseline_cannot_be_compared(self):
        t = toy_record()
        c = study.base("fluted", "flow")
        cfg = study.prescribe(c, film_data())
        base = study.solve(t, c, cfg)
        base[0]["end"]["water_j"] += 0.05
        with self.assertRaises(ValueError):
            test.run(t, c, cfg, base)
