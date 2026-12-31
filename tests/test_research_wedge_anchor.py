"""A register changes at a signal or a single yes/no response, never at the truth."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from drillbench.studio.lamina import RADIUS
from drillbench.studio.wedge import Wedge
from scripts.research.wedge_cut import Track, Alert
from scripts.research.wedge_anchor import (
    NearWall,
    margin,
    INSPECTIONS,
    inspections,
    reset,
    see,
    INSPECTION_SECONDS,
)


class Tool:
    """Only measured poses, commands and their clock are available in this stub."""

    def __init__(self, track, y=1.5):
        self.tip = track.pose(y, 0.45)
        self.commands = 0
        self.path = []
        self.signal = None
        self.at_alert = None

    def go(self, motion):
        self.tip = np.array(motion.goal)
        self.path.append((self.tip.copy(), motion.speed))
        self.commands += 3

    def fork(self):
        return deepcopy(self)


class Recalibration(TestCase):
    def setUp(self):
        self.track = Track(Wedge(thickness=8, inner_y_deg=26, outer_y_deg=14), "along")

    def test_recover_signed_height_in_planned_groove_frame(self):
        for y in (-1.5, 0.0, 1.5):
            for m in (-0.5, 0, 0.5):
                centre = self.track.pose(y, m)
                self.assertAlmostEqual(margin(self.track, centre), m)
                centre[0] = 0.15
                self.assertAlmostEqual(margin(self.track, centre), m)

    def test_ignore_early_noise_but_keep_listening(self):
        m = NearWall(self.track)
        for expected, depth in [(False, 1.01), (True, 0.99)]:
            b = np.zeros((50, 7))
            b[:, :3] = self.track.pose(1.5, depth)
            b[24:, 6] = 4.0
            alarm = m.alert(b)
            self.assertEqual(expected, alarm is not None)
        self.assertEqual(m.ignored, 1)
        self.assertEqual(alarm.index, 76)

    def test_anchor_uses_event_position_not_the_later_packet_end(self):
        r = Tool(self.track)
        r.signal = Alert(11, self.track.pose(-0.8, 0.32))
        r.at_alert = 0.1
        outcomes = {}

        def save(m, name, reason, **kw):
            outcomes[name] = (m, kw)

        reset(r, self.track, save, reference=True)
        self.assertEqual(set(outcomes), {"anchor", "anchor55"})
        for key, goal in (("anchor55", 0.55), ("anchor", 0.45)):
            v, fields = outcomes[key]
            self.assertAlmostEqual(fields["reset_mm"], 0.32)
            self.assertAlmostEqual(margin(self.track, v.path[-2][0]), 0.32 - goal)
            self.assertAlmostEqual(v.path[0][0][2], r.tip[2] + 2)
            self.assertEqual(v.path[1][0][1], 1.5)
            self.assertEqual(r.commands, 0)

    def test_held_out_methods_only_get_the_shallower_depth(self):
        out = {}

        def save(r, key, reason, **kw):
            out[key] = kw["reset_mm"] - margin(self.track, r.path[-2][0])

        arm = Tool(self.track)
        arm.signal = Alert(14, self.track.pose(0.7, 0.40))
        reset(arm, self.track, save)
        inspections(arm, self.track, 1.5, save, observe=lambda *_: True)
        self.assertEqual(set(out), {"anchor", "inspect02", "inspect10"})
        for value in out.values():
            self.assertAlmostEqual(value, 0.45)

    def test_only_one_bit_is_visible(self):
        c = SimpleNamespace(area=0.22)
        self.assertIs(see(c, 0.2), True)
        self.assertIs(see(c, 1.0), False)

    def test_two_thresholds_share_motion_until_a_different_answer(self):
        root = Tool(self.track)
        outcomes = {}
        queries = []

        def observe(r, cutoff):
            # A physical lift above the tilted top must precede every look.
            self.assertGreater(r.tip[2], self.track.w.heights(*r.tip[:2])[0] + RADIUS)
            queries.append(cutoff)
            return cutoff == 0.2 or len(queries) > 2

        def save(r, name, reason, **kw):
            outcomes[name] = (r, reason, kw)

        inspections(root, self.track, 1.5, save, observe=observe, final_mm=0.45)
        self.assertEqual(set(outcomes), set(INSPECTIONS))
        self.assertEqual(sorted(queries), [0.2, 1.0, 1.0])
        for name, value in INSPECTIONS.items():
            r, why, m = outcomes[name]
            count = 1 if value == 0.2 else 2
            self.assertEqual(len(m["checks"]), count)
            self.assertAlmostEqual(m["reset_mm"], 0.60 - (count - 1) * 0.30)
            self.assertAlmostEqual(
                margin(self.track, r.path[-2][0]), m["reset_mm"] - 0.45
            )
            self.assertEqual(why, "inspected")
            self.assertAlmostEqual(
                m["wait_s"] + sum(f["motion_s"] for f in m["checks"]),
                count * INSPECTION_SECONDS,
            )
            self.assertAlmostEqual(INSPECTION_SECONDS, 5.4)
            self.assertFalse(any(x["seen"] for x in m["checks"][:-1]))
            self.assertTrue(m["checks"][-1]["seen"])

    def test_no_hole_confirmed_is_not_a_success(self):
        out = {}

        def save(r, name, reason, **kw):
            out[name] = (reason, kw)

        inspections(Tool(self.track), self.track, 1.5, save, observe=lambda r, t: False)
        self.assertEqual(len(out), 2)
        for reason, values in out.values():
            self.assertIsNone(values["reset_mm"])
            self.assertEqual(reason, "not_seen")
            self.assertEqual(len(values["checks"]), 5)

    def test_unconfirmed_control_does_not_follow_a_positive_sibling_into_a_last_cut(
        self,
    ):
        history = {}

        def simulate(first_only):
            def observe(r, a):
                return first_only and a == 0.2 and r.tip[1] > 0 and r.commands > 32

            def save(r, name, reason, **kw):
                history[(first_only, name)] = (r, reason, kw)

            inspections(Tool(self.track), self.track, 1.5, save, observe=observe)

        simulate(False)
        simulate(True)
        a, b = [history[k, "inspect10"][0] for k in (False, True)]
        self.assertEqual(history[True, "inspect02"][1], "inspected")
        self.assertEqual(a.commands, b.commands)
        np.testing.assert_array_equal(a.tip, b.tip)

    def test_two_last_depths_share_all_binary_observations(self):
        history = {}

        def save(r, name, reason, **kw):
            history[name] = (r, kw)

        inspections(
            Tool(self.track),
            self.track,
            1.5,
            save,
            observe=lambda r, a: True,
            reference=True,
        )
        for name in INSPECTIONS:
            r, info = history[name + "_55"]
            control, ref = history[name]
            self.assertEqual(info, ref)
            self.assertEqual(len(info["checks"]), 1)
            self.assertAlmostEqual(margin(self.track, r.path[-2][0]), 0.05)
            self.assertAlmostEqual(margin(self.track, control.path[-2][0]), 0.15)
