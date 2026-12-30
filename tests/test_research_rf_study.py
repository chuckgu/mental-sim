"""Prospective comparisons for two electrodes and the frozen occlusion rule."""

from dataclasses import replace
from unittest import TestCase
import numpy as np

from drillbench.studio.rf_task import Observation, trajectory
from drillbench.studio.probe_path import TARGETS, station
from drillbench.studio.field_view import COUNTS
from scripts.research.occult_fit import frozen
from scripts.research.rf_study import Policy, Case, design, profile, reduce_trace


def view(n):
    a = np.full((*COUNTS.shape, 3), 255, np.uint8)
    xy = np.argwhere(COUNTS > 0)[:n]
    a[xy[:, 0], xy[:, 1], 1] = 127
    return a


def simulate(c, counts=(0, 0, 0, 0)):
    policy = Policy(c, frozen())
    dt = 0.003 / c.n
    at = TARGETS["first"]
    height = 0.0
    total = 0.0
    prev = None
    photo = view(0)
    for k in range(111):
        if k >= 107:
            photo = view(counts[k - 107])
        o = Observation(
            k / 10,
            at.tip_mm,
            station(at),
            c.height_cm,
            True if prev is None else prev.irrigation,
            None,
            (1.0, 1.0, 1.0),
            photo,
            height,
            c.shape,
        )
        action = policy(o)
        if k == 110:
            return total, at, height, action.status
        if action.power_w:
            assert height == action.closure_mm and at == TARGETS[action.target]
        for _ in range(round(0.1 / dt)):
            at, height = trajectory(at, height, action, dt)
        total += action.power_w * action.pulse_ms * 0.001
        prev = action


class Protocol(TestCase):
    def test_exact_pairs_controls_and_uncertainties_are_frozen(self):
        cases = list(design())
        self.assertEqual(len(cases), 31)
        self.assertEqual(len({s.label for s in cases}), 31)
        self.assertEqual(sum(s.n == 6 for s in cases), 4)
        for s in cases:
            if s.n == 6:
                self.assertIn(replace(s, n=3), cases)
        self.assertEqual({c.watts for c in cases}, {0, 10, 20, 40})
        self.assertEqual({c.depth_mm for c in cases}, {0.0, 0.44, 0.88})
        self.assertEqual({c.shape for c in cases}, {"split", "coaxial"})
        self.assertEqual({c.gap_mm for c in cases}, {2 / 3, 4 / 3, 2.0})
        self.assertEqual({c.height_cm for c in cases}, {30, 50, 70})
        self.assertEqual({c.saline_c for c in cases}, {20.0, 25.0, 32.0})
        self.assertEqual({c.cut for c in cases if c.watts == 0}, {True, False})
        self.assertEqual(len(profile()["source"]), 64)

    def test_no_hidden_motion_and_each_trial_reaches_unloaded_assay(self):
        for c in design():
            amount, position, final, decision = simulate(c)
            self.assertEqual(station(position), "lift")
            self.assertEqual(decision, "dry")
            self.assertEqual(final, 0)
            self.assertAlmostEqual(amount, c.scheduled_j)
        self.assertEqual(Case("base").scheduled_j, 12.0)
        self.assertEqual(Case("three", pattern="three").scheduled_j, 12.0)

    def test_only_frozen_spatial_rule_at_endpoint(self):
        for counts, answer in [
            ((0, 0, 0, 64), "dry"),
            ((540, 322, 540, 540), "bleeding"),
            ((89, 112, 119, 119), "unchecked"),
            ((0, 0, 0, 65), "unchecked"),
        ]:
            self.assertEqual(simulate(Case("base"), counts)[3], answer)
        with self.assertRaises(ValueError):
            Policy(Case("base"), replace(frozen(), vein_min=321))
        with self.assertRaises(ValueError):
            reduce_trace([])

    def test_trace_reducer_keeps_nonrecovery_and_all_four_counts(self):
        from drillbench.studio.field_view import pack

        trace = [
            dict(
                time_s=k / 10,
                view=pack(view(min(540, k))),
                front_mm=[0.0, 0.0],
                epidural_rise_c=0.03,
                latent_bleed_ml_min=0.4,
            )
            for k in range(111)
        ]
        m = reduce_trace(trace)
        self.assertEqual(m["first_rim_s"], [None, None])
        self.assertEqual(m["final_dark_cells"], [107, 108, 109, 110])
        self.assertIsNone(m["below_limit_s"])
        self.assertAlmostEqual(m["rise_1s_c"], 0.03)
