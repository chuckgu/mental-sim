"""One actual wet episode is the unit of comparison."""

from copy import deepcopy
from dataclasses import asdict, replace
import unittest

import numpy as np
from scripts.research.flex_episode import CASES, move
from scripts.research.flex_plan import additions
from scripts.research.flex_pair import rig_command, verify_pair, interval, instruments


class Pairing(unittest.TestCase):
    def test_only_the_valve_or_the_period_changes(self):
        cases = list(additions())
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({c.key for c in cases}), 6)
        self.assertEqual([c.case for c in cases if not c.closed], list(CASES))
        self.assertEqual([c.period_us for c in cases], [1000] * 4 + [2000, 1000])
        for c in cases:
            a = move(3)
            other = rig_command(a, c)
            self.assertEqual(other.arm, a.arm)
            self.assertEqual(other.water, replace(a.water, valve=not c.closed))
            self.assertTrue(a.water.valve)
            if c.closed:
                self.assertIsNone(other.water.feed(50).vacuum_mmhg)

    def test_interval_uses_100ms_and_adaptive_weights(self):
        samples = np.zeros(
            103, dtype=[("time_s", float), ("dt_s", float), ("load_n", float)]
        )
        samples["dt_s"] = 0.001
        samples["dt_s"][-2:] = 0.0005
        samples["time_s"] = np.cumsum(samples["dt_s"])
        samples["load_n"][:2] = 100.0
        samples["load_n"][2] = 2.0
        samples["load_n"][-1] = 1.0
        mean, peak = interval(samples)
        self.assertAlmostEqual(mean, 0.025)
        self.assertEqual(peak, 2.0)
        self.assertEqual(interval(samples[:0]), (0.0, 0.0))

    def test_cannot_attribute_a_shorter_or_diverted_trajectory_to_suction(self):
        def frame(a):
            return dict(
                time_s=0.1,
                command=asdict(a),
                mouth_mm=list(a.water.mouth_mm),
                tip_mm=(1.0, 2.0, 3.0),
            )

        case = list(additions())[-1]
        a = move(3)
        x = [frame(a)]
        y = [frame(rig_command(a, case))]
        self.assertTrue(verify_pair(x, y, closed=True))
        self.assertFalse(verify_pair(x, y, closed=False))
        self.assertFalse(verify_pair(x, y * 2, closed=True))
        self.assertTrue(x[0]["command"]["water"]["valve"])
        for key in ("mouth_mm", "tip_mm"):
            changed = deepcopy(y)
            changed[0][key] = [0.0, 0.0, 0.0]
            self.assertFalse(verify_pair(x, changed, closed=True))

    def test_measures_accepted_tissue_steps_without_inventing_a_zero_time_contact(self):
        t = dict(
            peak_mm=0.1,
            max_balance_n=0.0,
            max_burr_n=0.0,
            max_lift_n=0.0,
            max_lip_n=0.0,
            contact_s=0.0,
            first_s=None,
        )
        a = dict(
            through_s=1.0,
            opened_mm2=1.0,
            tissue=t,
            verdict="other",
            peak_wet_cells=20,
            wet_speed_mm_s=1.0,
            changed_pixels=20,
        )
        b = dict(a, tissue=dict(t, first_s=2.0, contact_s=0.1))
        diff = instruments(a, b)
        self.assertIsNone(diff["first_delta_ms"])
        self.assertEqual(diff["contact_delta_ms"], 100.0)
        self.assertTrue(diff["changed_touch"])

    def test_live_refinement_keeps_the_sampling_and_checks_a_closed_valve(self):
        from scripts.research.flex_episode import course
        from scripts.research.flex_pair import Bench
        from drillbench.studio.laminotomy import CHANNELS, SAMPLES

        e = Bench(CASES["tube-dura"], list(additions())[-1], packets=4096)
        obs = e.step(next(course("tube-dura")))
        self.assertAlmostEqual(e.time_s, 0.1)
        self.assertEqual(obs.arm.shape, (SAMPLES, len(CHANNELS)))
        t = e.machine.tape.trial.samples["dt_s"]
        self.assertEqual(t.max(), 0.001)
        self.assertAlmostEqual(t.sum(), 0.1)
        self.assertFalse(e.entry.action.valve)
        self.assertEqual(e.trace[-1]["suction_ml_min"], 0.0)
