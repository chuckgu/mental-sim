"""Inspect local obscuration using only the same public movie and valve history."""

from dataclasses import replace
from unittest import TestCase

import numpy as np
from drillbench.studio.field_view import COUNTS, VIEW_SHAPE
from drillbench.studio.occult import Observation, finish
from scripts.research.occult_policy import Policy, ENDINGS, ALL_ENDINGS
from scripts.research.occult_area import AreaRule, Occlusion

N = int(np.count_nonzero(COUNTS))


def picture(dark=0):
    v = np.zeros(VIEW_SHAPE, dtype=np.uint8)
    y, x = np.nonzero(COUNTS)
    v[y, x, :] = 128
    v[y[:dark], x[:dark], 1] = 127
    return v


def movie(start, end):
    for t in range(230, 301):
        yield Observation(
            t / 10,
            (0.81, 0.70, 0.65),
            (4, 1, 3),
            50.0,
            t == 230,
            t == 230,
            -20.0,
            view=picture(start if t == 230 else end),
        )


class SpatialDecision(TestCase):
    def test_preexisting_shadow_does_not_count_as_new(self):
        self.assertEqual(len(ENDINGS), 3)
        self.assertEqual(ALL_ENDINGS, (*ENDINGS, "area"))
        for first, last, expected in [
            (0, 81, "bleeding"),
            (60, 81, "dry"),
            (81, 60, "dry"),
            (10, 64, "dry"),
            (10, 65, "bleeding"),
        ]:
            run = Occlusion(AreaRule(54 / N))
            for o in movie(first, last):
                run.update(o)
            self.assertEqual(run.report(), finish(expected))
            self.assertEqual(run.growth, (last - first) / N)

    def test_moving_outside_camera_and_blue_does_not_change_decision(self):
        monitor = Occlusion(AreaRule(0.1))
        for o in movie(12, 12):
            if o.time_s == 30.0:
                o.view[COUNTS == 0] = 255
                o.view[:, :, 2] = 0
            monitor.update(o)
        self.assertEqual(monitor.growth, 0.0)
        self.assertEqual(monitor.report(), finish("dry"))

    def test_same_pressure_drop_and_commands_only_terminal_report_changes(self):
        a = Policy("fixed50", "area", rule=AreaRule(0.1))
        b = Policy("fixed50", "release")
        for o in movie(20, 140):
            if o.time_s < 30.0:
                self.assertEqual(a(o), b(o))
            else:
                self.assertEqual(a(o), finish("bleeding"))
                self.assertEqual(b(o), finish("bleeding"))
        a = Policy("fixed50", "area", rule=AreaRule(0.1))
        b = Policy("fixed50", "release")
        for o in movie(20, 140):
            o = replace(o, transmission_rgb=(0.88, 0.87, 0.86))
            a_out, b_out = a(o), b(o)
        self.assertEqual(a_out, finish("bleeding"))
        self.assertEqual(b_out, finish("unchecked"))

    def test_no_decision_with_dropped_clock_open_valve_or_no_picture(self):
        for change in [
            None,
            {"time_s": 28.1},
            {"view": None},
            {"valve": True},
            {"irrigation": True},
        ]:
            run = Occlusion(AreaRule(0.1))
            for o in movie(0, N):
                if o.time_s == 28.0:
                    if change is None:
                        continue
                    o = replace(o, **change)
                run.update(o)
            self.assertIsNone(run.growth)
            self.assertEqual(run.report(), finish("unchecked"))

    def test_invalid_thresholds_and_accidental_use_by_legacy_procedures(self):
        for v in [None, True, -0.1, 1.01, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                AreaRule(v)
        with self.assertRaises(ValueError):
            Policy("fixed50", "release", rule=AreaRule(0.1))
