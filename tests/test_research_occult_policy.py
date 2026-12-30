"""Only public fields can drive the five frozen strategies and reports."""

from dataclasses import asdict, replace
from unittest import TestCase

from drillbench.studio.occult import Observation, Pressure, finish
from drillbench.studio.cannula import PORTAL
from scripts.research.occult_policy import (
    POLICIES,
    ENDINGS,
    Policy,
    classify,
    fixtures,
    PRIMARY_S,
    FINAL_S,
)
from scripts.research.pressure_hold import Hold


def observation(t=0.0, rgb=(1.0, 1.0, 1.0), pressure=None):
    args = (t, rgb, PORTAL, 50.0, True, True, -20.0)
    return Observation(*args) if pressure is None else Pressure(*args, pressure)


RED = (0.83, 0.4, 0.3)
GRAY = (0.31, 0.31, 0.31)


class Design(TestCase):
    def test_balanced_pairs_move_only_the_source_within_each_pair(self):
        cases = list(fixtures())
        self.assertEqual(len(set(cases)), 18)
        self.assertEqual(len({c.label for c in cases}), 18)
        self.assertEqual(len(set(POLICIES)), 5)
        self.assertEqual(len(set(ENDINGS)), 3)
        self.assertEqual(len(cases) * len(POLICIES), 90)
        self.assertEqual((PRIMARY_S, FINAL_S), (23.0, 30.0))
        for c in cases:
            q = c.scenario()
            i = (0.061, 0.143, 0.463).index(q.r_out)
            j = (8.3, 28.0, 49.1).index(c.source)
            self.assertEqual(q.offset_ms, 3 * ((j - i) % 3))
            self.assertEqual(q.lesion.vein, not c.dry)
            self.assertEqual(q.lesion.pressure_mmhg, 8.3 if c.dry else c.source)
            self.assertEqual(q.lesion.k, 3e-5 if c.dry else 1.0e-4)
            self.assertIn(replace(c, dry=not c.dry), cases)
        self.assertEqual(
            [
                c.scenario().offset_ms
                for c in cases
                if c.r_out == 0.143 and not c.dry and c.source == 28.0
            ],
            [0],
        )

    def test_incomplete_or_interrupted_light_is_never_clear(self):
        v = [observation(i / 10, (0.94, 0.9, 0.8)) for i in range(4)]
        self.assertEqual(classify(v), finish("dry"))
        self.assertEqual(classify(v[:3]), finish("unchecked"))
        r = [replace(o, transmission_rgb=RED) for o in v]
        self.assertEqual(classify(r), finish("bleeding"))
        self.assertEqual(classify(r[:-1] + [v[-1]]), finish("unchecked"))
        self.assertEqual(
            classify(v[:-1] + [replace(v[-1], time_s=0.7)]), finish("unchecked")
        )
        self.assertEqual(
            classify([replace(o, transmission_rgb=GRAY) for o in v]),
            finish("unchecked"),
        )

    def test_mixed_clocks_and_forbidden_instruments_are_rejected(self):
        for args in [
            ("bad", "release"),
            ("fixed75", "wait"),
            ("hold", "wait"),
            ("fixed50", "other"),
        ]:
            with self.assertRaises(ValueError):
                Policy(*args)
        with self.assertRaises(ValueError):
            Policy("hold", "release")(observation())
        with self.assertRaises(ValueError):
            Policy("fixed50", "release")(observation(pressure=18.0))

    def test_colour_arms_latch_valve_and_time_only_uninterrupted_red(self):
        for strategy, goal in (("colour50", 50.0), ("colour60", 60.0)):
            policy = Policy(strategy, "release")
            self.assertTrue(policy(observation()).valve)
            first = policy(observation(0.1, RED))
            self.assertEqual(first.height_cm, goal)
            self.assertFalse(first.valve)
            self.assertFalse(policy(observation(3.0, GRAY)).valve)
            self.assertFalse(policy(observation(3.1, RED)).hemostasis)
            self.assertFalse(policy(observation(6.0, RED)).hemostasis)
            self.assertTrue(policy(observation(6.1, RED)).hemostasis)

    def test_sensor_arm_reuses_the_separate_study_law(self):
        ref = Hold()
        control = Policy("hold", "image")
        for i in range(62):
            o = observation(i / 10, RED, 24.0)
            a = control(o)
            self.assertEqual(asdict(a), dict(asdict(ref(o)), irrigation=True))
        self.assertTrue(a.hemostasis)

    def test_same_cut_four_endings_with_a_matched_wait(self):
        image, release, refer, wait = [
            Policy("fixed50", k) for k in ("image", "release", "refer", "wait")
        ]
        for i in range(230):
            commands = [p(observation(i / 10)) for p in (image, release, refer, wait)]
            self.assertEqual(len(set(commands)), 1)
            self.assertEqual(commands[0].vacuum_mmhg, -20)
        self.assertEqual(image(observation(23.0)), finish("dry"))
        self.assertEqual(refer(observation(23.0)), finish("bleeding"))
        for i in range(230, 300):
            r = release(observation(i / 10, RED))
            w = wait(observation(i / 10, RED))
            self.assertFalse(r.irrigation or r.valve)
            self.assertTrue(w.irrigation and w.valve)
            self.assertEqual(w.mouth_mm, r.mouth_mm)
        self.assertEqual(release(observation(30.0, RED)), finish("bleeding"))
        self.assertEqual(wait(observation(30.0)), finish("unchecked"))
        self.assertEqual(Policy("fixed75", "image")(observation()).height_cm, 75.0)
