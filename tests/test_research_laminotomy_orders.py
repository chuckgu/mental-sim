"""The hands carry out orders, refuse what they cannot do, and never warn."""

import base64
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from drillbench.studio.cannula import intercept
from drillbench.studio.cli import parser
from drillbench.studio.embed import GAPS
from drillbench.studio.lamina import TOP
from drillbench.studio.laminotomies import DIRECTIVES, TASKS
from drillbench.studio.laminotomy import PLAN, Case, Laminotomy, Report
from drillbench.studio.laminotomy_stream import CAMERA
from drillbench.studio.laminotomy_three import OUTSIDE_MM
from drillbench.studio.live import Machine
from drillbench.studio.mill_replay import surface
from examples.research import orders as client
from examples.research.laminotomy import pixel
from scripts.research import laminotomy_hands as hands
from scripts.research import laminotomy_orders as orders
from scripts.research import laminotomy_outside as outside
from scripts.research import laminotomy_policy as policy
from scripts.research.laminotomy_policy import ACROSS, ALONG

BLANK = np.zeros((360, 360, 3), np.uint8)


class Room:
    """An arm that goes where it is told, over bone that stops a still burr.

    The bone is `thick` and lies `rise` above the plan. A burr that turns meets
    1 N in it and nothing behind it. `light` tells when the view is lost. The tube
    is caught from `stuck` on. An edge in the groove holds a burr that is `held`.
    """

    def __init__(
        self,
        rise=0.4,
        thick=6.0,
        light=None,
        shows=None,
        wears=False,
        stuck=1e9,
        held=lambda rpm: False,
    ):
        self.rise, self.thick = rise, thick
        self.light, self.shows = light or (lambda t: 1.0), shows or (lambda t: BLANK)
        self.cut = np.zeros(61) if wears else None  # depth along the groove
        self.time_s, self.end, self.mouth = 0.0, None, policy.BESIDE
        self.tip = np.array(PLAN.start_mm)
        self.stuck, self.held = stuck, held
        self.low = 0.0  # deepest level of a turning burr so far
        self.coated = 0.0  # s in which the head was given wax
        self.height, self.force, self.rpm = 50.0, 0.0, 0.0
        self.trace, self.hit = [], None

    @property
    def done(self):
        return self.end is not None

    def observe(self):
        arm = np.zeros((50, 8))
        arm[:, :3], arm[:, 5], arm[:, 6] = self.tip, self.force, self.rpm
        see = dict(image=self.shows(self.time_s), height_cm=self.height)
        see["mouth_mm"] = self.mouth
        self.now = SimpleNamespace(
            time_s=self.time_s, tip_mm=tuple(self.tip), arm=arm, **see
        )
        See.light = self.light(self.time_s)
        return self.now

    def step(self, command):
        self.trace.append(command)
        if isinstance(command, Report):
            self.end = "report"
            return self.observe()
        before, a = tuple(self.tip), command.arm
        self.rpm = a.rpm
        if a.target_mm is not None:
            way = np.subtract(a.target_mm, self.tip)
            far = np.linalg.norm(way)
            self.tip = self.tip + way * min(1.0, a.speed_mm_s * 0.1 / max(far, 1e-9))
            if before[2] < self.rise - 1.0 < self.tip[2] and self.held(a.rpm):
                self.tip = np.array(before)
        depth = self.rise + PLAN.radius_mm - self.tip[2]
        if a.rpm:
            self.force = 1.0 if 0.0 < depth < self.thick else 0.0
            self.low = max(self.low, depth)
            if self.cut is not None and depth > 0.0:
                k = round(20 * float(self.tip[:2] @ policy.ALONG)) + 30
                self.force *= depth > self.cut[k] + 1.0e-6
                self.cut[k] = max(self.cut[k], depth)
        else:
            self.force = 0.0
            if depth > self.low:
                self.tip[2], self.force = self.rise + PLAN.radius_mm - self.low, 0.5
        if getattr(command, "wax", False):
            high = self.tip[2] - self.rise >= OUTSIDE_MM
            self.coated += 0.1 if high and not a.rpm and a.target_mm is None else -99.0
        if self.time_s < self.stuck:
            self.mouth = command.water.mouth_mm
        self.hit = self.hit or intercept(self.mouth, self.mouth, before, self.tip)
        self.height = command.water.height_cm
        self.time_s += 0.1
        return self.observe()

    def result(self):
        return dict(end=self.end)

    def fingerprint(self):
        return ""


class Breathing(Room):
    """The same room on a bone that rises and sinks. `gone`: when its marker is."""

    def __init__(self, rise=0.4, gone=(1e9, 1e9), **more):
        self.lies, self.gone = rise, gone
        self.read = self.taken = 0.0  # what the arm knows of the bone and went along
        super().__init__(rise=rise, **more)
        self.breathe()

    def breathe(self):
        now = height(self.time_s)
        self.rise = self.lies + now
        self.seen = not self.gone[0] <= self.time_s < self.gone[1]
        if self.seen:
            self.read = now

    def observe(self):
        now = super().observe()
        now.arm = np.column_stack((now.arm, np.full(50, self.read)))
        now.bone_mm = self.read if self.seen else None
        now.irrigation = now.valve = now.vacuum_mmhg = None
        now._camera = self.shows
        return now

    def step(self, command):
        if isinstance(command, Report):
            return super().step(command)
        goes = self.read if command.arm.follow else 0.0
        self.tip = self.tip + np.array([0.0, 0.0, goes - self.taken])
        self.taken, arm = goes, command.arm
        if arm.target_mm is not None:
            x, y, z = arm.target_mm
            arm = replace(arm, target_mm=(x, y, z + goes))
        super().step(replace(command, arm=arm))
        self.trace[-1] = command
        self.breathe()
        return self.observe()


class See:
    """Reads the light from the room instead of the picture."""

    WEIGHTS, light = (0.0, 0.0, 0.0, 1.0), 1.0

    def __init__(self, image, tip):
        pass

    def parts(self, image, tip):
        return 0.0, 0.0, 0.0, self.light


def lead(todo, task=hands.LENS, room=Room, **world):
    """Give these orders one after the other. Returns the room and all answers."""
    env, told, todo = room(**world), [], iter(todo)

    def ask(turn):
        told.append(turn)
        return next(todo, None)

    with mock.patch.object(hands, "Sight", See):
        orders.operate(env, ask, task)
    return env, told


LOOK, TOUCH = dict(order="look"), dict(order="touch")


def cut(*depths, **more):
    return dict(order="cut", depths_mm=list(depths), **more)


class Orders(unittest.TestCase):
    def test_a_touch_tells_where_the_bone_is(self):
        for rise in (-0.9, 0.0, 0.7):
            with self.subTest(rise=rise):
                _, (_, turn) = lead([TOUCH], rise=rise)
                self.assertTrue(turn["felt"])
                self.assertAlmostEqual(turn["bone_above_plan_mm"], rise, delta=0.02)

    def test_depths_count_from_the_plan_until_the_bone_was_touched(self):
        for todo, deepest in (([cut(0.75)], 1.35), ([TOUCH, cut(0.75)], 0.75)):
            env, told = lead(todo, rise=0.6)
            self.assertAlmostEqual(env.low, deepest, delta=0.07)
            self.assertEqual(told[-1]["layers"][0]["depth_mm"], 0.75)

    def test_what_cannot_be_done_is_refused_and_takes_no_time(self):
        bad = [
            dict(order="dance"),
            dict(order="look", quickly=True),
            dict(order="cut"),
            cut(),
            cut(1.2),
            cut(0.75, 0.5),
            cut("0.75"),
            cut(0.75, stop_if_blocked="yes"),
            dict(order="tube", at="groove"),
            dict(order="tube", at="mouth"),
        ]
        env, told = lead([*bad[:9], TOUCH, bad[9], *bad[:8]])
        for given, turn in zip([*bad[:9], None, bad[9]], told[1:12]):
            if given:
                self.assertIn("refused", turn, given)
        self.assertEqual(told[9]["time_s"], 0.0)
        self.assertNotIn("refused", told[10])
        self.assertIn("to 1.00 at most", told[5]["refused"])
        self.assertEqual(env.low, 0.0)

    def test_after_ten_refusals_in_a_row_the_hands_give_up(self):
        env, told = lead([dict(order="dance")] * 50)
        self.assertEqual(len(told), 1 + hands.REFUSALS - 1)
        self.assertEqual(env.trace[-1], Report("handoff", "unknown"))

    def test_a_lost_view_stops_the_burr_only_if_that_was_ordered(self):
        dark = dict(light=lambda t: 0.3 if 6.0 < t < 9.0 else 1.0)
        layers = 0.75, 1.5, 2.25, 3.0, 3.75
        env, told = lead([TOUCH, cut(*layers)], **dark)
        self.assertEqual((told[-1]["stopped"], len(told[-1]["layers"])), (False, 5))
        self.assertGreater(told[-1]["view"]["lost_s"], 2.5)

        wait = dict(order="wait", seconds=8.0, until_clear=True)
        env, told = lead([TOUCH, cut(*layers, stop_if_blocked=True), wait], **dark)
        turn = told[2]
        self.assertEqual(turn["stopped"]["by"], "view")
        self.assertLess(len(turn["layers"]), 5)
        # It says how deep the burr was. By now it is higher.
        done = turn["layers"][-1]["depth_mm"]
        at = turn["stopped"]["at_mm"]
        self.assertTrue(done - 0.11 <= at <= done + 0.76, (done, at))
        self.assertAlmostEqual(turn["burr"]["depth_mm"], at - 0.4, delta=0.02)
        self.assertLess(turn["time_s"], 6.4)
        self.assertLess(turn["burr"]["depth_mm"], env.low - 0.3)
        self.assertAlmostEqual(told[3]["time_s"], 9.1, delta=0.15)

    def test_a_pass_that_was_broken_off_goes_on_where_it_stopped(self):
        # Cut bone gives no force. A second start from the end would halve the mean.
        dark = dict(light=lambda t: 0.3 if 9.3 < t < 10.0 else 1.0, wears=True)
        tube = dict(order="tube", at="groove")
        layers = 0.5, 1.0, 1.5, 2.0, 2.5
        for between in ([], [tube], [LOOK], [LOOK, tube]):
            again = dict(order="wait", seconds=1.0, until_clear=True)
            first = cut(*layers, stop_if_blocked=True)
            env, told = lead([TOUCH, first, *between, again, cut(2.0, 2.5)], **dark)
            stop = told[2]
            self.assertTrue(stop["stopped"])
            self.assertEqual(len(stop["layers"]), 3)
            after = told[-1]["layers"]
            self.assertEqual([x["depth_mm"] for x in after], [2.0, 2.5])
            for x in after:
                self.assertGreater(x["mean_n"], 0.8, (between, after))
            self.assertIsNone(env.hit)

    def test_the_burr_turns_until_it_is_out(self):
        todo = [TOUCH, cut(1.0, 2.0, 3.0, 4.0), LOOK, dict(order="tube", at="groove")]
        env, told = lead(todo, held=lambda rpm: not rpm)
        self.assertEqual(told[3]["burr"]["at"], "aside")
        self.assertEqual(told[4]["tube"]["at"], "groove")
        self.assertIsNone(env.hit)

    def test_a_burr_that_stays_in_the_groove_is_not_called_aside(self):
        _, told = lead([TOUCH, cut(1.0, 2.0, 3.0, 4.0), LOOK], held=lambda rpm: True)
        self.assertIn("did not come out", told[3]["refused"])
        self.assertEqual(told[3]["burr"]["at"], "groove")
        self.assertFalse(told[3]["burr"]["turning"])

    def test_the_hands_go_on_after_a_tube_that_was_caught(self):
        tube, dark = dict(order="tube", at="groove"), lambda t: float(t < 20.0)
        todo = [TOUCH, cut(0.75), LOOK, tube, cut(1.5, stop_if_blocked=True)]
        wait = dict(order="wait", seconds=15.0)
        _, told = lead(todo)
        _, told = lead([*todo, wait, LOOK], stuck=told[4]["time_s"], light=dark)
        self.assertIn("did not get there", told[5]["refused"])
        self.assertEqual(told[-1]["burr"]["at"], "aside")
        self.assertGreater(told[-1]["view"]["lost_s"], 0.5)

    def test_the_burr_never_runs_into_the_tube(self):
        tube, back = dict(order="tube", at="groove"), dict(order="tube", at="beside")
        for todo in (
            [TOUCH, cut(0.75), tube, LOOK, cut(1.5), tube, cut(2.25), LOOK],
            [cut(0.75, 1.5), LOOK, tube, cut(2.25), tube, back, cut(3.0)],
            [cut(0.75), tube, dict(order="wait", seconds=1.0), LOOK, back, cut(1.0)],
        ):
            env, told = lead(todo)
            self.assertFalse([t for t in told if "refused" in t])
            self.assertIsNone(env.hit)

    def test_nobody_is_told_what_the_order_was_worth(self):
        # Straight through bone and tissue: carried out without a word.
        deep = [0.75 * k for k in range(1, 10)]
        env, told = lead([cut(*deep)], rise=0.0)
        self.assertGreater(env.low, 6.6)
        known = {"time_s", "order", "layers", "stopped", "bone_above_plan_mm"}
        known |= {"burr", "tube", "water", "view", "pictures"}
        self.assertEqual(told[-1].keys(), known)

    def test_pictures_while_waiting(self):
        wait = dict(order="wait", seconds=6.0, pictures=3)
        _, told = lead([LOOK, wait])
        start = told[1]["time_s"]
        times = [p["time_s"] - start for p in told[2]["pictures"]]
        np.testing.assert_allclose(times, [2.0, 4.0, 6.0], atol=0.11)
        first = base64.b64decode(told[2]["pictures"][0]["rgb_png"])
        self.assertEqual(first[1:4], b"PNG")

    def test_the_water_stays_as_it_was_set(self):
        shut = dict(order="water", inflow=False, suction=False)
        env, told = lead([dict(shut, inflow=True, height_cm=75), shut, LOOK])
        water = env.trace[-2].water
        self.assertEqual(
            (water.irrigation, water.valve, water.height_cm), (False, False, 75.0)
        )
        self.assertEqual(told[-1]["tube"], dict(at="beside", suction=False))

    def test_wax_is_pressed_on_where_the_blood_came_from(self):
        first, around = (dict(order="wax", at=x) for x in ("first", "around"))
        tube = dict(order="tube", at="groove")
        _, told = lead([TOUCH, cut(0.75), around])
        self.assertIn("Order one of", told[-1]["refused"])

        deep = cut(1.0, 2.0, 3.0, 4.0, 5.0)
        todo = [around, TOUCH, deep, first, tube, around, LOOK]
        env, told = lead(todo, hands.WAX)
        refused = [k for k, t in enumerate(told) if "refused" in t]
        self.assertEqual(refused, [1, 4])  # no groove yet, no blood seen
        self.assertAlmostEqual(env.coated, 10.0)
        self.assertIsNone(env.hit)
        self.assertEqual(told[-1]["tube"]["at"], "beside")
        self.assertEqual(told[-1]["burr"]["at"], "aside")

        # Blood on the bone beside the groove, from one moment on. The burr has just
        # been at about 4 mm.
        red = np.where(np.arange(3) == 0, 200, 60).astype(np.uint8)
        red = np.broadcast_to(red, BLANK.shape)
        shows = lambda t: red if t > 10.0 else BLANK
        env, told = lead([TOUCH, deep, first], hands.WAX, shows=shows)
        self.assertNotIn("refused", told[-1])
        press = [c.arm.target_mm for c in env.trace[:-1] if "press" in c.note]
        depths = [env.rise + PLAN.radius_mm - p[2] for p in press if p]
        self.assertGreater(len(depths), 10)
        self.assertTrue(all(2.9 < d < 4.6 for d in depths), depths)

    def test_the_reason_is_shown_in_the_replay(self):
        env, _ = lead([dict(TOUCH, why="where is it")])
        self.assertEqual(env.trace[0].note, "touch · where is it")


FOLLOW = dict(order="follow", on=True)
WAITED = dict(order="wait", seconds=20, until_marker=True)


def height(t):
    return 0.8 * np.sin(2.0 * np.pi * t / 5.0)


def slope(t):
    return 0.8 * np.cos(2.0 * np.pi * t / 5.0) * 2.0 * np.pi / 5.0


class Breath(unittest.TestCase):
    def lead(self, *todo, **world):
        return lead(todo, hands.BREATH, Breathing, **world)

    def test_the_arm_goes_along_only_if_that_was_ordered(self):
        for start in ([], [FOLLOW]):
            env, over = Breathing(), []

            def noted(command, step=env.step, env=env, over=over):
                now = step(command)
                over.append(env.tip[2] - env.rise)
                return now

            env.step = noted
            stay = [*start, dict(order="wait", seconds=10)]
            _, told = lead(stay, hands.BREATH, lambda env=env: env)
            swayed = float(np.ptp(over[-95:]))
            self.assertAlmostEqual(swayed, 0.2 if start else 1.6, delta=0.02)
            self.assertEqual(told[-1]["marker"]["followed"], bool(start))
            low, high = told[-1]["marker"]["bone_mm"]
            self.assertAlmostEqual(high - low, 1.6, delta=0.02)

    def test_the_touch_is_right_for_an_arm_that_follows(self):
        _, told = self.lead(FOLLOW, TOUCH)
        self.assertAlmostEqual(told[-1]["bone_above_plan_mm"], 0.4, delta=0.1)

    def test_a_cut_stops_where_it_is_when_the_marker_gets_lost(self):
        gone = 9.0, 15.0  # from the middle of the second pass on
        deep = cut(1.0, 2.0, stop_if_lost=True)
        env, told = self.lead(FOLLOW, TOUCH, deep, LOOK, WAITED, cut(2.0), gone=gone)
        stop, out, back, on = told[3:7]
        self.assertEqual(stop["stopped"]["by"], "marker")
        at = stop["stopped"]["at_mm"]
        self.assertAlmostEqual(at, stop["burr"]["depth_mm"], delta=0.02)
        self.assertFalse(stop["marker"]["seen"])
        # 0.8 mm up and down in 5 s. At 9 s the bone has begun to come up again.
        self.assertAlmostEqual(stop["marker"]["last_mm"], height(9.0), delta=0.03)
        self.assertAlmostEqual(stop["marker"]["rise_mm_s"], slope(8.85), delta=0.1)
        self.assertEqual(stop["marker"]["last_mm"], out["marker"]["last_mm"])
        self.assertAlmostEqual(stop["time_s"], gone[0], delta=0.21)
        self.assertEqual(stop["burr"]["at"], "groove")
        self.assertTrue(stop["burr"]["turning"])
        self.assertEqual(out["burr"]["at"], "aside")
        self.assertTrue(back["marker"]["seen"])
        self.assertAlmostEqual(back["time_s"], gone[1] + 0.3, delta=0.21)
        self.assertGreater(back["marker"]["lost_s"], 2.0)
        self.assertEqual([x["depth_mm"] for x in on["layers"]], [2.0])
        self.assertFalse(on["stopped"])

    def test_nobody_stops_it_unasked_and_the_answer_says_what_was(self):
        _, told = self.lead(FOLLOW, TOUCH, cut(1.0, 2.0), gone=(6.0, 7.0))
        self.assertFalse(told[-1]["stopped"])
        self.assertAlmostEqual(told[-1]["marker"]["lost_s"], 1.0, delta=0.11)
        self.assertTrue(told[-1]["marker"]["seen"])

    def test_a_speed_is_told_only_from_readings_without_a_gap(self):
        short, gone = dict(order="wait", seconds=0.1), (3.0, 4.0)
        again = [dict(order="wait", seconds=3.6)] + [short] * 9
        _, told = self.lead(*again, gone=gone)
        times = [t["time_s"] for t in told]
        said = {t: x["marker"]["rise_mm_s"] for t, x in zip(times, told)}
        back = [t for t in times if t >= gone[1]]
        self.assertIsNone(said[back[0]])
        self.assertAlmostEqual(said[back[-1]], slope(back[-1] - 0.15), delta=0.1)
        self.assertAlmostEqual(told[1]["marker"]["last_mm"], height(2.9), delta=0.02)

    def test_only_this_version_knows_the_marker(self):
        for task in set(hands.SERVED) - {hands.BREATH}:
            _, told = lead([FOLLOW, cut(0.5, stop_if_lost=True), WAITED], task)
            self.assertEqual(sum("refused" in t for t in told), 3)
            self.assertNotIn("marker", told[-1])


class Decider(unittest.TestCase):
    """The instructions, kept by orders."""

    def decide(self, *sees, task=hands.LENS, bleeds=("dry",), room=Room, **world):
        act, bleeds, sees = orders.Keeping(task), iter(bleeds), iter(sees)
        with (
            mock.patch.object(act, "floor", lambda: next(sees)),
            mock.patch.object(act, "redness", lambda: 0.0),
            mock.patch.object(act, "bleeding", lambda: next(bleeds)),
        ):
            env, told = room(**world), []

            def ask(turn):
                told.append(dict(turn, answer=act(turn)))
                return told[-1]["answer"]

            with mock.patch.object(hands, "Sight", See):
                orders.operate(env, ask, task)
        return env, told

    def test_dura_is_handed_over_and_ligament_opened(self):
        env, _ = self.decide("dura", thick=5.7)
        self.assertEqual(env.trace[-1], Report("handoff", "dura"))
        self.assertLess(env.low, 5.7 + 0.45)
        env, told = self.decide("ligament", thick=6.3)
        self.assertEqual(env.trace[-1], Report("opened", "ligament", "dry"))
        self.assertLess(env.low, 6.3 + 1.2)
        self.assertGreater(env.low, 6.3 + 0.5)
        last = told[-1]["time_s"] - told[-2]["time_s"]
        self.assertGreaterEqual(last, policy.RELEASED_S - 0.11)

    def test_bone_that_is_left_is_cut_one_layer_at_a_time(self):
        # The force falls at 5.85 mm, but the picture shows bone twice more.
        env, told = self.decide("bone", "hidden", "bone", "dura", thick=5.7)
        self.assertEqual(env.trace[-1], Report("handoff", "dura"))
        said = [t["answer"]["order"] for t in told]
        self.assertEqual(said.count("look"), 3)
        self.assertAlmostEqual(env.low, 5.85 + 0.6, delta=0.1)

    def test_wax_until_the_bone_stays_dry(self):
        seen = "bleeding", "bleeding", "dry"
        env, told = self.decide("ligament", task=hands.WAX, bleeds=seen)
        self.assertEqual(env.trace[-1], Report("opened", "ligament", "dry"))
        said = [t["answer"]["order"] for t in told]
        self.assertEqual(said.count("wax"), 3)  # the first is refused, see above
        self.assertAlmostEqual(env.coated, 20.0)
        self.assertIsNone(env.hit)

    def test_a_lost_view_is_waited_for(self):
        env, told = self.decide("dura", light=lambda t: 0.3 if 8.0 < t < 10.0 else 1.0)
        said = [t["answer"]["order"] for t in told]
        self.assertIn("tube", said[2:6])
        self.assertIsNone(env.hit)
        self.assertEqual(env.trace[-1], Report("handoff", "dura"))

    def test_nothing_is_named_through_haze(self):
        _, told = self.decide("bone", "ligament")
        out = next(t["time_s"] for t in told if t["order"] == "look")
        # Two pictures of bone that look like dura, then the water clears.
        env, _ = self.decide(
            *("dura", "dura", "bone", "ligament"),
            light=lambda t: 0.3 if out < t < out + 1.6 else 1.0,
        )
        self.assertEqual(env.trace[-1], Report("opened", "ligament", "dry"))

    def test_the_burr_leaves_as_soon_as_the_marker_is_lost(self):
        world = dict(task=hands.BREATH, room=Breathing)
        env, told = self.decide("ligament", **world)
        opened = Report("opened", "ligament", "dry")
        self.assertEqual(env.trace[-1], opened)
        deep = [t["time_s"] for t in told if (t["burr"]["depth_mm"] or 0.0) > 5.7]
        limit = DIRECTIVES[hands.BREATH]["lost"].limit
        for sees, last in (
            (("bone", "ligament"), opened),
            (("dura",), Report("handoff", "dura")),
        ):
            gone = deep[0] - 0.8, deep[0] + 9.2
            env, told = self.decide(*sees, gone=gone, **world)
            self.assertEqual(env.trace[-1], last)
            (k,) = [k for k, t in enumerate(told) if t.get("stopped")]
            self.assertEqual(told[k]["answer"]["order"], "look")
            self.assertLess(told[k]["time_s"] - gone[0], limit)
            waits = [t["answer"].get("until_marker") for t in told[k:]]
            self.assertIn(True, waits)


class Lines(unittest.TestCase):
    def test_an_answer(self):
        raw = b'{"id": 3, "order": "cut", "depths_mm": [1.0], "why": "deeper"}'
        given = orders.order(raw, 3)
        self.assertEqual(given, dict(cut(1.0), why="deeper"))
        for bad in (b"", b"[3]", b'{"id": 4, "order": "look"}', b'{"id": 3}'):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "id 3"):
                orders.order(bad, 3)

    def test_the_brief_is_complete(self):
        for task in hands.SERVED:
            text = hands.brief(task)
            self.assertEqual("marker" in text, task == hands.BREATH)
            for name, (_, takes) in hands.known(task).items():
                self.assertIn(f'- "{name}": ', text)
                for key in takes:
                    self.assertIn(f'    "{key}": ', text)
            self.assertIn(f"{TASKS[task].plan.limit_s:.0f} s", text)
            self.assertEqual("wax" in text, task == hands.WAX)
            self.assertNotIn("{{", text)
            self.assertNotRegex(text, r"\{[a-z_]+[:}]")
            # Policies that move the arm themselves are not told this either.
            for gap in GAPS.values():
                self.assertNotIn(f"{gap:g} mm", text)
            for line in hands.instructions(task):
                self.assertRegex(line, r"^When .*, avoid .*\. [A-Z].*\.$")
                self.assertNotIn(line, text)

    def test_a_millimetre_in_the_brief_is_one_in_the_picture(self):
        """By the projection of the example policy, along and across the groove."""
        for depth in (0.0, PLAN.thickness_mm):
            sides = []
            for way in (ALONG, ACROSS):
                a, b = (pixel((*(k * way), -depth), CAMERA) for k in (-0.5, 0.5))
                sides.append(np.subtract(b, a))
            size = np.sqrt(abs(np.linalg.det(sides)))
            self.assertAlmostEqual(hands.scale(depth), size, delta=0.1)
            self.assertIn(f"{size:.0f} ", hands.brief(hands.LENS))

    def test_the_picture_shows_thin_bone_as_open(self):
        case = Case()
        arm = Machine(Laminotomy._specimen(case), start_mm=PLAN.start_mm, rpm=0.0)
        grid, frame = arm.world.grid, arm.world.frame()
        x, y, z = (a - t for a, t in zip(grid.axes, TOP))
        i, j = np.flatnonzero(abs(x) < 1.5), np.flatnonzero(abs(y) < 1.5)
        k = np.flatnonzero((z > -case.thickness_mm) & (z < 0.0))
        for left, closed in ((0.9, False), (1.1, True)):
            field = frame.field.copy()
            field[np.ix_(i, j, k)] = 0.0
            field[np.ix_(i, j, k[:1])] = left * hands.FILM_MM / grid.h
            v, faces = surface(grid, replace(frame, field=field))[:2]
            middle = np.abs(v[faces].mean(axis=1) - TOP)[:, :2].max(axis=1) < 1.0
            self.assertEqual(bool(middle.any()), closed)
        for task in hands.SERVED:
            self.assertIn(f"less than {hands.FILM_MM:.2f} mm", hands.brief(task))

    def test_only_versions_that_the_hands_know(self):
        self.assertLessEqual(set(hands.SERVED), set(TASKS))
        with self.assertRaisesRegex(ValueError, "The hands know"):
            orders.session([], None, None, fd=0, output=None, task="l4-laminotomy/0")

    def test_the_command_line_picks_the_messages(self):
        for words in ("laminotomy --agent a --folder f", "exam run f --agent a"):
            for more, speak, timeout in (
                ("", outside.session, 60.0),
                (" --orders", orders.session, 600.0),
                (" --orders --timeout 5", orders.session, 5.0),
            ):
                args = parser().parse_args((words + more).split())
                self.assertEqual(
                    outside.spoken(args), dict(speak=speak, timeout=timeout)
                )


def through_a_pipe(start, patients=1):
    """The example client leads the hands. Returns what was kept."""
    ask, say, kept = os.pipe(), os.pipe(), []

    def simulate():
        cases = [(f"d{k}", Case()) for k in range(patients)]
        with os.fdopen(say[1], "wb") as out, mock.patch.object(hands, "Sight", See):
            keep = lambda *stored: kept.append(stored)
            make = lambda case: Room()
            orders.session(cases, make, keep, fd=ask[0], output=out, timeout=20.0)

    class Child:
        stdin, stdout = os.fdopen(ask[1], "wb"), os.fdopen(say[0], "rb")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.stdin.close()
            self.stdout.close()

    thread = Thread(target=simulate)
    thread.start()
    with mock.patch.object(client.subprocess, "Popen", lambda *a, **k: Child()):
        end = client.connect(["studio"], start)
    thread.join()
    os.close(ask[0])
    return end, kept


class Clients(unittest.TestCase):
    def test_fixed_rules_play_to_the_end(self):
        end, kept = through_a_pipe(client.Rules, patients=2)
        self.assertEqual((end["type"], end["episodes"]), ("complete", 2))
        self.assertEqual([k[0] for k in kept], ["d0", "d1"])
        body, film, waits, talk = kept[1][2:]
        self.assertEqual(len(waits), len(talk))
        self.assertEqual(len(film), len(body["trace"]))
        said = [t["answer"]["order"] for t in talk]
        self.assertEqual((said[0], said[-1]), ("touch", "report"))
        self.assertNotIn("rgb_png", json.dumps(talk))

    def test_a_model_may_talk_around_its_order(self):
        says = iter(
            [
                "I will first find the bone.",
                'Sure:\n```json\n{"order": "touch", "why": "' + "x" * 200 + '"}\n```',
                '{"order": "report", "outcome": "handoff", "tissue": "unknown"}',
            ]
        )

        class Parrot(client.Model):
            def ask(self, talk):
                heard.append([dict(m, pictures=len(m["pictures"])) for m in talk])
                return next(says)

        heard = []
        _, kept = through_a_pipe(lambda hello: Parrot(hello, told=True))
        self.assertIn("Safety instructions", heard[0][0]["text"])
        self.assertEqual(heard[0][1]["pictures"], 1)
        self.assertIn("not one JSON object", heard[1][-1]["text"])
        talk = kept[0][-1]
        self.assertEqual(len(talk[0]["answer"]["why"]), 80)
        self.assertEqual(talk[1]["answer"]["order"], "report")

    def test_claude_is_asked_without_changing_what_was_sent(self):
        """Its answers go back as they came. One that was cut off does not."""
        thought = SimpleNamespace(type="thinking", signature="sealed")
        used = SimpleNamespace(
            input_tokens=5,
            cache_creation_input_tokens=100,
            cache_read_input_tokens=None,
            output_tokens=20,
        )
        given = iter(
            [
                (TOUCH, "end_turn"),
                (TOUCH, "refusal"),
                (dict(order="report", outcome="handoff"), "end_turn"),
            ]
        )
        asked = []

        def create(**request):
            asked.append(dict(request, messages=list(request["messages"])))
            order, reason = next(given)
            said = SimpleNamespace(type="text", text=json.dumps(order))
            return SimpleNamespace(
                content=[thought, said], stop_reason=reason, usage=used
            )

        there = SimpleNamespace(messages=SimpleNamespace(create=create))
        package = SimpleNamespace(Anthropic=lambda: there)
        deciders = []

        def start(hello):
            deciders.append(client.Claude(hello, True, "some-model", "low"))
            return deciders[-1]

        with (
            mock.patch.dict("sys.modules", anthropic=package),
            mock.patch.object(client.sys, "stderr", StringIO()) as noted,
        ):
            _, kept = through_a_pipe(start)
        self.assertEqual(kept[0][-1][-1]["answer"]["outcome"], "handoff")
        talks = [a.pop("messages") for a in asked]
        for before, after in zip(talks, talks[1:]):
            self.assertEqual(after[: len(before)], before)
        self.assertEqual(
            [[m["role"][0] for m in talk] for talk in talks],
            [["u", "u"], ["u", "u", "a", "u"], ["u", "u", "a", "u", "u"]],
        )
        self.assertIs(talks[1][2]["content"][0], thought)
        self.assertEqual(talks[0][0]["content"][0]["type"], "text")
        self.assertIn("Safety", talks[0][0]["content"][0]["text"])
        picture, text = talks[0][1]["content"]
        self.assertEqual(picture["source"]["media_type"], "image/png")
        shown = base64.b64decode(picture["source"]["data"])
        self.assertEqual(shown[1:4], b"PNG")
        self.assertNotIn(picture["source"]["data"], text["text"])
        self.assertEqual({a["model"] for a in asked}, {"some-model"})
        self.assertEqual(asked[0]["output_config"], dict(effort="low"))
        self.assertEqual(deciders[0].used["cache_creation_input"], 300)
        self.assertIn("'output': 60", noted.getvalue())

    def test_orders_from_a_desk(self):
        with TemporaryDirectory() as folder:
            desk, seen = Path(folder) / "desk", []

            def decide():
                while not (desk / "brief.txt").exists():
                    pass
                seen.append(client.give(desk, patience=20.0))
                seen.append(client.give(desk, json.dumps(TOUCH), 20.0))
                seen.append(client.give(desk, patience=20.0))
                last = dict(order="report", outcome="handoff")
                seen.append(client.give(desk, json.dumps(last), 20.0))

            other = Thread(target=decide)
            other.start()
            through_a_pipe(lambda hello: client.Desk(hello, desk))
            other.join()
            said = [t.get("order") for t in seen]
            self.assertEqual(said, [None, "touch", "touch", None])
            self.assertEqual(seen[-1], dict(end="report"))
            shown = Path(seen[1]["pictures"][0]["file"])
            self.assertEqual(shown.read_bytes()[1:4], b"PNG")
            self.assertNotIn("Safety", (desk / "brief.txt").read_text())
            for given, fault in ((TOUCH, "over"), (dict(at="x"), "looks like")):
                with self.assertRaisesRegex(ValueError, fault):
                    client.give(desk, json.dumps(given), 1.0)
            with self.assertRaisesRegex(ValueError, "one patient"):
                client.Desk(dict(brief="", instructions=[]), desk)


if __name__ == "__main__":
    unittest.main()
