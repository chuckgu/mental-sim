"""The inlet-loss clock starts at the recorded depth, before the next command."""

from dataclasses import replace
from unittest import TestCase

import numpy as np

from drillbench.studio.drill_source import Passage
from scripts.research import drill_series as study
from scripts.research import drill_stop as stop
from tests.test_research_drill_series import film_data


def spaced(*, whole=False):
    p = Passage((1, 1, 18), 1 / 3)
    for i in range(18):
        # Cross the target in the interior of a tick. A whole-cell step can
        # land exactly on a threshold, holding it for 49 ticks before the
        # next removal. Keep that separate edge case below.
        amount = [1.0 if i == 0 or whole else 0.75]
        if i < 17 and not whole:
            amount.append(0.25)
        ids = np.arange(17 - i, 17 - i - len(amount), -1)
        p.add(0.002, ids, np.array(amount), np.full(len(ids), 0.00001))
        for _ in range(49):
            p.add(0.002, np.array([], dtype=np.int32), np.empty(0), np.empty(0))
    return p.finish(np.full(p.shape, 2), {})


class Delay(TestCase):
    def test_immediate_and_late_crossing_are_distinct(self):
        def point(t, active, after):
            return dict(delay_s=t, canal_c=active, post_c=after)

        r = [point(0, 42, 43), point(0.1, 42, 44), point(0.2, 41, 42)]
        a = stop.first(r, 43)
        self.assertEqual(a, dict(last_s=0, first_s=0.1, when="after_stop"))
        self.assertEqual(
            stop.first(r, 47), dict(last_s=0.2, first_s=None, when="censored")
        )
        self.assertEqual(stop.first([point(0, 44, 42)], 43)["when"], "before_loss")
        self.assertEqual(stop.first([point(0, 42, 44)], 43)["when"], "after_stop")
        self.assertIsNone(stop.first([point(0, 42, 44)], 43)["last_s"])
        self.assertEqual(stop.first([r[0], point(0.1, 44, 42)], 43)["when"], "cutting")

    def test_reuse_warmed_state_until_through_cut(self):
        c = study.base("fluted", "flow")
        cfg = study.prescribe(c, film_data())
        tape = spaced()
        r = stop.delay(tape, c, cfg)
        self.assertEqual([x["target_mm"] for x in r], [2, 1, 0.5])
        for event, row, count in zip(tape.stops, r, [6, 3, 1], strict=True):
            self.assertAlmostEqual(row["loss_s"], 0.002 * (event.index + 1))
            self.assertEqual(len(row["stops"]), count)
            self.assertEqual(row["limit"], "breakthrough")
            self.assertGreater(row["before"]["effluent_j"], 0)
            self.assertEqual(row["stops"][0]["input_j"], row["before"]["input_j"])
            for j, p in enumerate(row["stops"]):
                self.assertEqual(p["delay_s"], j / 10)
                self.assertEqual(p["effluent_j"], row["before"]["effluent_j"])
                self.assertGreater(p["remaining_mm"], 0)
                self.assertLess(p["max_error_j"], 1.0e-10)
            self.assertAlmostEqual(row["at_43"]["last_s"], (count - 1) / 10)
            self.assertIsNone(row["at_47"]["first_s"])

    def test_plateau_does_not_backdate_loss_before_recorded_trigger(self):
        c = study.base("fluted", "flow")
        t = spaced(whole=True)
        rows = stop.delay(t, c, study.prescribe(c, film_data()))
        for event, r in zip(t.stops, rows, strict=True):
            self.assertEqual(r["loss_s"], 0.002 * (event.index + 1))
            self.assertAlmostEqual(r["loss_s"] + r["stops"][-1]["delay_s"], 1.602)

    def test_no_guess_beyond_end_of_drive_or_with_wrong_inlet(self):
        c = study.base("fluted", "flow")
        cfg = study.prescribe(c, film_data())
        tape = spaced()
        end = tape.stops[-1].index + 1
        n = tape.offsets[end]
        short = replace(
            tape,
            dt=tape.dt[:end],
            offsets=tape.offsets[: end + 1],
            cells=tape.cells[:n],
            heat=tape.heat[:n],
            left=tape.left[:n],
        )
        row = stop.delay(short, c, cfg)[-1]
        self.assertEqual(row["limit"], "end_of_drive")
        self.assertEqual(len(row["stops"]), 1)
        self.assertIsNone(row["at_43"]["first_s"])
        with self.assertRaises(ValueError):
            stop.delay(short, c, replace(cfg, bath=replace(cfg.bath, flow_ml_min=0)))
