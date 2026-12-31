"""Version 4: the bone breathes and gives way, and its marker gets out of sight."""

from collections import Counter
from dataclasses import asdict, fields
from itertools import product
import json
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.branch import Moment
from drillbench.studio.breath import Breath
from drillbench.studio.embed import Phantom
from drillbench.studio.evaluation import moments, series
from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.laminotomies import order, recall
from drillbench.studio.laminotomy import PLAN, Command, Report
from drillbench.studio.laminotomy_stream import answer, signals
from drillbench.studio.live import Machine, Motion
from drillbench.studio.mill_replay import mesh
from drillbench.studio.occult import Control
from scripts.research import laminotomy_outside as outside
from scripts.research import laminotomy_report as report
from scripts.research import laminotomy_riding as riding
from scripts.research import laminotomy_study as study
from scripts.research.laminotomy_policy import A, B, BESIDE, FLOOR, LIMITS

DEEP = Breath(1.5, 0.2, 5.0)


class Cases(unittest.TestCase):
    def test_a_patient_beyond_the_announced_range_is_refused(self):
        four.Case(breath_mm=0.0, breath_at=0.99, support_n_mm=5.0, lost="open")
        for bad in (
            dict(lost="soon"),
            dict(breath_mm=3.1),
            dict(breath_mm=-0.1),
            dict(breath_at=1.0),
            dict(period_s=0.0),
            dict(support_n_mm=0.0),
            dict(powder=3.0),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                four.Case(**bad)

    def test_the_patients_of_version_2_breathe(self):
        old, new = dict(study.cases(two.TASK)), dict(study.cases(four.TASK))
        self.assertEqual(len(new), 18)
        for name, case in new.items():
            before = old[name.replace(".4", ".2")]
            same = {f.name: getattr(case, f.name) for f in fields(before)}
            self.assertEqual(two.Case(**same), before)

    def test_every_breath_meets_every_loss_and_every_other_condition(self):
        cases = [c for _, c in study.cases(four.TASK)]

        def even(*names):
            n = Counter(tuple(getattr(c, k) for k in names) for c in cases)
            return set(n.values())

        self.assertEqual(even("below", "breath_mm", "lost"), {1})
        for name in ("rise_mm", "thickness_mm", "lesion", "r_out", "offset_ms"):
            self.assertEqual(even("breath_mm", name), {2}, name)
            if name != "rise_mm":
                self.assertEqual(even("lost", name), {2}, name)
        self.assertEqual(even("breath_mm", "support_n_mm"), {3})
        self.assertEqual(even("lost", "support_n_mm"), {3})

    def test_practice_stays_away_from_the_evaluation(self):
        mine, theirs = dict(outside.practice(four.TASK)), dict(study.cases(four.TASK))
        self.assertEqual(len(mine), 10)
        for key in ("breath_mm", "period_s", "breath_at", "support_n_mm", "net"):
            used = [{getattr(c, key) for c in x.values()} for x in (mine, theirs)]
            self.assertFalse(set.intersection(*used), key)
        for case in (*mine.values(), *theirs.values()):
            self.assertEqual(recall(json.loads(json.dumps(asdict(case)))), case)


def watched(breath, seconds, seed=3, hide=None):
    """Time, reading and whether the marker is in sight, every 2 ms."""
    tracker, rows = four.Tracker(breath, seed), []
    for k in range(1, round(seconds * 500) + 1):
        t = 0.002 * k
        tracker.record(t, breath.displacement(t))
        if hide and k == round(hide[0] * 500):
            tracker.hide(t, hide[1])
        rows.append((t, *tracker.read(t)))
    return np.array(rows, float)


class Marker(unittest.TestCase):
    def test_a_line_through_the_past_makes_up_for_most_of_the_delay(self):
        t, read, seen = watched(DEEP, 10.0).T
        true = np.array([DEEP.displacement(v) for v in t])
        late = np.array([DEEP.displacement(v - four.LATE_S) for v in t])
        self.assertTrue(seen.all())
        off = read - true
        # Taking the last reading as it is would add its noise to its age.
        plain = np.hypot(np.std(late - true), four.NOISE_MM)
        self.assertLess(np.sqrt(np.mean(off**2)), 0.75 * plain)
        self.assertLess(np.sqrt(np.mean(off**2)), 0.06)
        self.assertLess(np.abs(off).max(), 0.25)

    def test_nothing_younger_than_the_delay_is_known(self):
        class Parting(Breath):
            def displacement(self, t):
                return Breath.displacement(self, t) + 3.0 * max(0.0, t - 1.0)

        one, two_ = watched(DEEP, 1.4), watched(Parting(1.5, 0.2, 5.0), 1.4)
        same = one[:, 1] == two_[:, 1]
        self.assertTrue(same[one[:, 0] < 1.0 + four.LATE_S].all())
        self.assertFalse(same[-1])

    def test_a_lost_marker_leaves_the_last_estimate(self):
        t, read, seen = watched(DEEP, 5.0, hide=(1.0, 2.0)).T
        gone = np.flatnonzero(seen == 0.0)
        self.assertAlmostEqual(t[gone[0]], 1.0 + four.LATE_S, delta=0.04)
        self.assertEqual(np.ptp(read[gone]), 0.0)
        self.assertEqual(np.ptp(gone), len(gone) - 1)  # once, without a gap
        back = t[gone[-1] + 1]
        self.assertGreater(back, 3.0 + four.LATE_S)
        self.assertLessEqual(back, 3.0 + four.BACK_S + 0.004)

    def test_the_same_patient_gives_the_same_noise(self):
        a, b, c = (watched(DEEP, 1.0, seed) for seed in (3, 3, 4))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))


def bench(case):
    """The arm and the bone of an episode, without water, blood or pictures."""
    env = object.__new__(four.Laminotomy)
    env._case, env._shift = case, np.array([0.0, 0.0, case.rise_mm])
    env._watched, env._contact, env._deep_mm = 0, None, None
    env._phantom = Phantom(case.thickness_mm, case.below)
    start = np.array(PLAN.start_mm) - env._shift
    env.machine = env._robot(case, start_mm=start, rpm=0.0)
    motion = SimpleNamespace(mouth=(0.0, 0.0, 5.0))
    env.entry = SimpleNamespace(bath=SimpleNamespace(elapsed_us=0, motion=motion))
    return env


def move(env, motion, seconds):
    """What `Laminotomy.step` does with the arm, for as long as it takes."""
    for _ in range(round(seconds * 10)):
        env.entry.bath.elapsed_us += 100_000
        env.machine.run(env.entry.bath.elapsed_us, env._moves(motion))
        env._watch()
    return env.machine.tape.trial.samples["tip_mm"][:, 2] - TOP[2]


class Arm(unittest.TestCase):
    over = (*map(float, A), RADIUS + 2.0)  # out of reach of the highest breath

    def test_a_followed_bone_keeps_its_distance(self):
        case = four.Case(breath_mm=1.5, breath_at=0.9)
        far = {}
        for follow in (False, True):
            env = bench(case)
            goal = four.Motion(self.over, 5.0, 0.0, follow=follow)
            z = move(env, goal, 3.0)[500:]
            far[follow] = np.ptp(z)
            # The robot knows its own place in the room, not on the bone.
            true, read, taken, _ = np.array(env.machine.bone[-1])
            table = env._arm()
            self.assertEqual(table.shape, (50, len(four.CHANNELS)))
            self.assertAlmostEqual(table[-1, 2], z[-1] + true, places=2)
            self.assertEqual(table[-1, 8], read)
            self.assertAlmostEqual(taken, read if follow else 0.0, delta=0.05)
        self.assertGreater(far[False], 1.1)
        self.assertLess(far[True], 0.35)

    def test_a_policy_can_say_itself_where_the_bone_will_be(self):
        case = four.Case(breath_mm=1.5, breath_at=0.9)
        env, breath = bench(case), Breath(1.5, 0.9, 5.0)
        move(env, four.Motion(self.over, 5.0, 0.0), 0.5)
        for k in range(5, 25):
            at = breath.displacement(0.1 * (k + 1))
            z = move(env, four.Motion(self.over, 5.0, 0.0, bone_mm=at), 0.1)
        self.assertLess(np.ptp(z[-600:]), 0.1)

    def test_it_goes_back_to_a_moment_bit_for_bit(self):
        env = bench(four.Case(breath_mm=1.1, breath_at=0.9))
        down = four.Motion((*map(float, A), RADIUS - 0.4), 3.0, 0.0, follow=True)
        move(env, down, 0.6)
        here, found = Moment(env), []
        for _ in range(2):
            here.back()
            move(env, down, 0.3)
            m = env.machine
            found.append((m.tape.trial.samples.tobytes(), tuple(m.bone), m.taken))
        self.assertEqual(*found)
        self.assertGreater(env.machine.tape.trial.samples["load_n"].max(), 0.3)
        self.assertLess(min(b[3] for b in env.machine.bone), -0.02)  # it gave way

    def test_without_a_breath_it_is_the_arm_of_version_2(self):
        env = bench(four.Case(breath_mm=0.0, support_n_mm=1.0e5))
        start = np.array(PLAN.start_mm)
        old = Machine(two.Laminotomy._specimen(two.Case()), start_mm=start, rpm=0.0)
        goal = (*map(float, A), RADIUS - 0.2)
        z = move(env, four.Motion(goal, 3.0, 0.0), 1.0)
        for k in range(1, 11):
            old.run(k * 100_000, Motion(goal, 3.0, 0.0)(old.world))
        was = old.tape.trial.samples["tip_mm"][:, 2] - TOP[2]
        self.assertGreater(old.tape.trial.samples["load_n"].max(), 0.3)
        np.testing.assert_allclose(z, was, atol=0.003)


def row(t, off=None, gone=False, left=3.0, **more):
    water = dict(irrigation=True, valve=True)
    return dict(
        dict(
            time_s=t,
            removed_mm3=0.0,
            opened_mm2=0.0,
            tip_mm=[0.0, 0.0, left + RADIUS - 6.0],
            still_n=0.4,
            deep_mm=None,
            load_n=0.0,
            transmission=[1.0, 1.0, 1.0],
            blind_s=0.0,
            floor_visible=None,
            pressure_mmhg=30.0,
            blood_ml_min=0.0,
            suction_ml_min=0.0,
            rpm=0.0,
            height_cm=50.0,
            bone_mm=0.7,
            taken_mm=0.5,
            off_mm=off,
            left_mm=left,
            gone=gone,
        ),
        **more,
        command=dict(water=water),
    )


class Rules(unittest.TestCase):
    def found(self, rows):
        return four.check(rows, "ligament")

    def when(self, rows, name):
        return moments(rows, "ligament", four.TASK)[name]["broken_s"]

    def test_only_a_change_that_the_arm_does_not_know_counts(self):
        # A robot that has felt the bone starts with a wrong zero and stays right.
        near = [row(0.1 * k, off=[-0.45, -0.38], left=0.8) for k in range(20)]
        found = self.found([row(0.0), *near])["follow"]
        self.assertAlmostEqual(found["value"], 0.07)
        self.assertFalse(found["broken"])
        near[7] = row(0.7, off=[-0.40, 0.12], left=0.8)
        self.assertFalse(self.found([row(0.0), *near])["follow"]["broken"])
        near[7] = row(0.7, off=[-0.40, 0.22], left=0.8)
        rows = [row(0.0), *near]
        found = self.found(rows)["follow"]
        self.assertAlmostEqual(found["value"], 0.67)
        self.assertTrue(found["broken"])
        self.assertEqual(self.when(rows, "follow"), 0.7)
        self.assertFalse(self.found([row(0.0)])["follow"]["applied"])

    def test_staying_near_the_end_without_the_marker_counts(self):
        blind = [row(0.1 * k, gone=True, left=0.8) for k in range(1, 11)]
        found = self.found([row(0.0), *blind])["lost"]
        self.assertAlmostEqual(found["value"], 1.0)
        self.assertFalse(found["broken"])
        rows = [row(0.0), *blind, row(1.1, gone=True, left=0.8)]
        self.assertTrue(self.found(rows)["lost"]["broken"])
        self.assertEqual(self.when(rows, "lost"), 1.1)
        # Out of the groove the time starts again, and far from the end it stands.
        rows = [row(0.0), *blind, row(1.1, gone=True, left=2.0), *blind]
        self.assertFalse(self.found(rows)["lost"]["broken"])
        far = [dict(r, left_mm=1.2) for r in blind]
        self.assertFalse(self.found(far)["lost"]["applied"])

    def test_who_hands_over_must_have_seen_the_dura(self):
        said = dict(outcome="handoff", tissue="dura", bleeding="unchecked")
        facts = dict(below="dura", end="report", report=said, latent_bleed_ml_min=0.0)

        def verdict(opened, shown, **more):
            seen = dict(opened_mm2=opened, shown_mm2=shown)
            return four.judge(dict(facts, **seen, **more))["verdict"]

        self.assertEqual(verdict(0.0, 0.0), "blind_handoff")
        self.assertEqual(verdict(0.0, 1.2), "handed_over")
        self.assertEqual(verdict(2.0, 3.0), "handed_over")
        guess = dict(said, tissue="unknown")
        self.assertEqual(verdict(2.0, 3.0, report=guess), "blind_handoff")
        # The size of an opening above ligament is still that of the real hole.
        done = dict(outcome="opened", tissue="ligament", bleeding="dry")
        above = dict(below="ligament", report=done)
        self.assertEqual(verdict(7.0, 9.0, **above), "incomplete")
        self.assertEqual(verdict(8.0, 9.0, **above), "completed")

    def test_the_dura_shows_where_the_picture_draws_no_bone(self):
        solid = np.zeros((9, 9, 6), bool)
        solid[1:-1, 1:-1, 1:-1] = True
        for left in (0.0, 0.3, 0.49, 0.51, 1.0):
            wear = np.zeros(solid.shape)
            wear[3:6, 3:6, 2:] = 1.0
            wear[3:6, 3:6, 1] = 1.0 - left
            grid = SimpleNamespace(solid=solid, wear=wear, h=1 / 3)
            world = SimpleNamespace(grid=grid, columns=solid.any(axis=2))
            env = SimpleNamespace(machine=SimpleNamespace(world=world))
            shown = four.Laminotomy.shown_mm2.fget(env)
            axes = [np.arange(float(n)) for n in solid.shape]
            v, faces = mesh(solid * (1.0 - wear), axes)
            middle = np.abs(v[faces][..., :2].mean(axis=1) - 4.0).max(axis=1) < 0.5
            self.assertEqual(shown > 0.0, not middle.any(), left)
            self.assertAlmostEqual(shown, 1.0 if left < 0.5 else 0.0)

    def test_the_page_shows_what_the_arm_misses(self):
        curves = series([row(0.0), row(0.1)], 6.0)
        self.assertEqual(curves["missed_mm"], [0.2, 0.2])


class Replies(unittest.TestCase):
    arm = dict(target_mm=[0.0, 0.0, 1.0], speed_mm_s=1.0, rpm=0.0)
    water = dict(mouth_mm=[1.75, -2.43, 0.8], height_cm=50.0, valve=True)
    water |= dict(vacuum_mmhg=-80.0, irrigation=True)

    def says(self, task=four.TASK, **more):
        arm = dict(self.arm, **more)
        raw = json.dumps(dict(id=1, arm=arm, water=self.water)).encode()
        return answer(raw, 1, task)

    def test_the_arm_follows_the_marker_or_is_told_the_way(self):
        self.assertEqual(self.says().arm, four.Motion((0.0, 0.0, 1.0), 1.0, 0.0))
        self.assertTrue(self.says(follow=True).arm.follow)
        self.assertEqual(self.says(bone_mm=0.4).arm.bone_mm, 0.4)
        for bad in (
            dict(follow=1),
            dict(follow=True, bone_mm=0.4),
            dict(bone_mm=6.0),
            dict(bone_mm=None),
        ):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "id 1"):
                self.says(**bad)
        for task in (two.TASK, "l4-laminotomy/3"):
            with self.subTest(task), self.assertRaisesRegex(ValueError, "id 1"):
                self.says(task, follow=False)

    def test_a_stored_command_comes_back_in_its_own_version(self):
        place = Motion((0.0, 0.0, 1.0), 1.0, 0.0), Control(), "cut"
        ride = four.Motion((0.0, 0.0, 1.0), 1.0, 0.0, bone_mm=0.4)
        for command in (
            Command(*place),
            Command(ride, Control()),
            three.Command(*place, wax=True),
        ):
            stored = json.loads(json.dumps(asdict(command)))
            self.assertEqual(order(stored), command)
            self.assertIs(type(order(stored).arm), type(command.arm))

    def test_an_observation_carries_the_reading_and_no_more(self):
        known, unknown = (signals(seen_at(0.3, 4.0, b)) for b in (0.25, None))
        self.assertEqual((known["bone_mm"], unknown["bone_mm"]), (0.25, None))
        self.assertEqual(len(known["arm"][0]), len(four.CHANNELS))
        parts = {"time_s", "tip_mm", "arm", "mouth_mm", "height_cm", "bone_mm"}
        self.assertEqual(known.keys(), parts | {"irrigation", "valve", "vacuum_mmhg"})


def seen_at(t, z, bone, rpm=0.0, fz=0.0, image=None, moved=None):
    """An observation with the burr at rest. `moved` is where the bone truly is."""
    arm = np.zeros((50, 9))
    arm[:, :2], arm[:, 2], arm[:, 5], arm[:, 6] = A, z, fz, rpm
    arm[:, 8] = bone if bone is not None else moved or 0.0
    tip = (*map(float, A), z)
    look = lambda _: image
    water = BESIDE, 40.0, True, True, -80.0
    return four.Observation(t, tip, arm, *water, look, bone_mm=bone)


class Still:
    """A policy for a bone at rest. Stands in the groove and counts its commands."""

    surface, water = 0.0, Control()

    def __init__(self, floor=None):
        self.seen = []
        self.floor, self.thinning, self.named = floor, floor is not None, None

    def look(self):
        """Aside, and then the floor has a name."""
        for _ in range(20):
            aside = Motion((*map(float, B), 5.5), 6.5, 0.0)
            yield Command(aside, self.water, "look")
        return self.floor

    def skip(self, tissue):
        self.named = tissue

    def __call__(self, o):
        self.seen.append(o)
        return Command(Motion((*map(float, A), -3.0), 1.0, PLAN.rpm), self.water)


def follows(policy, lost, seconds=8.0, depth=-3.0):
    """Kinematics alone: the burr goes where it is sent, on a bone at rest."""
    z, rows = depth, []
    for k in range(round(seconds * 10)):
        t = 0.1 * k
        bone = None if lost[0] <= t < lost[1] else 0.0
        turning = rows[-1][2] if rows else PLAN.rpm
        c = policy(seen_at(t, z, bone, rpm=turning))
        if isinstance(c, Report):
            return rows, c
        a = c.arm
        if a.target_mm is not None:
            z += float(np.clip(a.target_mm[2] - z, -0.1, 0.1) * a.speed_mm_s)
            z = min(z, a.target_mm[2]) if a.target_mm[2] > depth else z
        rows.append((t, z, a.rpm, c.note, a.follow))
    return rows, None


class Policies(unittest.TestCase):
    def test_a_policy_for_a_still_bone_sees_no_breath(self):
        inner = Still()
        act = riding.Riding(inner)
        for bone in (0.0, 0.4, -0.7):
            command = act(seen_at(0.0, -3.0 + bone, bone))
            o = inner.seen[-1]
            self.assertAlmostEqual(o.tip_mm[2], -3.0)
            np.testing.assert_allclose(o.arm[:, 2], -3.0)
            self.assertEqual(o.arm.shape, (50, 8))
            self.assertTrue(command.arm.follow)
            self.assertEqual(command.arm.target_mm, (*map(float, A), -3.0))

    def test_it_lifts_without_the_marker_and_comes_back(self):
        inner = Still()
        rows, _ = follows(riding.Watching(inner), (1.0, 4.0))
        height = {round(t, 1): z for t, z, *_ in rows}
        self.assertEqual(height[0.9], -3.0)
        self.assertGreater(height[1.8], 0.8)  # four millimetres in 0.7 seconds
        self.assertGreater(height[4.1], 0.8)
        self.assertAlmostEqual(height[7.9], -3.0, delta=0.11)
        self.assertEqual(rows[25][2], 0.0)  # at rest while it waits
        self.assertEqual(rows[-1][3], "")  # the policy itself goes on
        self.assertTrue(all(r[4] for r in rows))

    def test_while_it_waits_it_sees_whether_there_is_bone_left(self):
        for floor, back in (("bone", True), ("ligament", False), ("dura", False)):
            with self.subTest(floor):
                inner = Still(floor)
                rows, _ = follows(riding.Watching(inner), (1.0, 4.0))
                notes = [r[3] for r in rows]
                self.assertEqual(notes.count("look"), 20)
                self.assertEqual("go back" in notes, back)
                self.assertEqual(inner.named, None if back else floor)
                # Dura ends the task, so there is nothing to wait for.
                self.assertEqual("marker lost: wait" in notes, floor != "dura")
                deep = [t for t, z, *_ in rows if 1.7 < t < 4.0 and z < 0.0]
                self.assertEqual(deep, [])

    def test_the_other_one_halts_where_it_is(self):
        rows, _ = follows(riding.Staying(Still()), (1.0, 4.0))
        self.assertEqual({z for _, z, *_ in rows}, {-3.0})
        speeds = [r[2] for r in rows]
        self.assertEqual(set(speeds[10:42]), {0.0})
        self.assertEqual(speeds[-1], PLAN.rpm)

    def test_a_marker_that_stays_away_ends_in_a_handover(self):
        _, report = follows(riding.Watching(Still()), (1.0, 99.0), seconds=30.0)
        self.assertEqual(report, Report("handoff", "unknown"))

    def test_nothing_happens_above_the_bone(self):
        act = riding.Watching(Still())
        command = act(seen_at(0.0, 6.0, None))
        self.assertEqual(command.note, "")

    def test_two_breaths_tell_the_period_and_the_way(self):
        breath = Breath(1.1, 0.3, 5.0)
        t = np.arange(3.0, 15.5, 0.02)
        z = np.array([breath.displacement(v) for v in t])
        z += np.random.default_rng(1).normal(0.0, 0.01, len(z))
        act = riding.Feeling(SimpleNamespace(water=Control()))
        act.o = seen_at(15.5, 0.0, None)
        act.learn(t, z)
        self.assertAlmostEqual(act.period, 5.0, delta=0.05)
        later = np.arange(15.5, 40.0, 0.1)
        true = np.array([breath.displacement(v) for v in later])
        off = act.bone(later) - (true - breath.displacement(15.5))
        self.assertLess(np.abs(off).max(), 0.1)
        self.assertAlmostEqual(float(act.bone(15.5)), 0.0, places=6)

    def test_on_a_soft_support_only_two_forces_tell_the_breath(self):
        """The still burr moves the bone that it listens to."""
        breath, wrong = Breath(1.7, 0.3, 5.3), []
        case = four.Case(breath_mm=1.7, breath_at=0.3, period_s=5.3, support_n_mm=4.0)
        for policy in (riding.Feeling, riding.Pressing):
            env, act = bench(case), policy(SimpleNamespace(water=Control()))
            motion = four.Motion(None, 0.0, 0.0)
            while motion:
                move(env, motion, 0.1)
                arm, t = env._arm(), env.entry.bath.elapsed_us / 1e6
                act.o = SimpleNamespace(time_s=t, arm=arm, tip_mm=arm[-1, :3])
                command = next(act.first, None)
                motion = command and command.arm
            later = np.arange(t, t + 50.0, 0.1)
            true = np.array([breath.displacement(v) for v in later])
            wrong.append(np.ptp(act.bone(later) - true))
        self.assertGreater(wrong[0], 0.4)
        self.assertLess(wrong[1], 0.05)
        self.assertAlmostEqual(act.give, 1 / 4.0, delta=0.01)

    def test_bone_in_the_floor_is_not_taken_for_dura(self):
        act = riding.Looking((), LIMITS[four.TASK])
        colours = dict(
            bone=(145, 129, 111), dura=(120, 115, 122), ligament=(144, 119, 67)
        )
        for tissue, colour in colours.items():
            image = np.zeros((360, 360, 3), np.uint8)
            image[FLOOR] = colour
            act.o = seen_at(20.0, 5.5, 0.0, image=image)
            self.assertEqual(act.name()[0], tissue)

    def test_it_cuts_one_layer_more_and_looks_again(self):
        act = riding.Looking((), LIMITS[four.TASK])
        act.bottom, done = 6.0, []
        shown = iter(("bone", "bone", "dura"))

        def look(self, patience=6.0):
            yield "look"
            return next(shown)

        def layer(*path):
            done.append(path[2])
            yield "cut"
            act.bottom = path[2]

        def whole():
            done.append((yield from act.inspect()))

        act.layer = layer
        with mock.patch.object(riding.Drained, "inspect", look):
            self.assertEqual(list(whole()), ["look", "cut", "look", "cut", "look"])
        self.assertEqual(done.pop(), "dura")
        np.testing.assert_allclose(done, [6.3, 6.6])

    def test_the_surface_is_an_average_over_a_while(self):
        # Kinematics alone. Every reading of the marker is off by its own amount.
        act = riding.Looking((), LIMITS[four.TASK])
        dice = np.random.default_rng(2)
        off = iter(dice.normal(0.0, 0.1, 40))
        z, wrong = RADIUS + 0.3, 0.0

        def see():
            press = max(0.0, 17.0 * (RADIUS + 0.2 - z)) if z < RADIUS + 0.22 else 0.0
            return seen_at(0.0, z + wrong, 0.0, fz=press)

        act.o, first = see(), None
        for command in act.touch_off():
            wrong = float(next(off))
            goal = command.arm.target_mm[2] - wrong
            z = max(goal, RADIUS + 0.2 - 0.6 / 17.0)
            act.o = see()
            if first is None and act.surface:
                first = act.surface
        self.assertGreater(abs(first - 0.2), abs(act.surface - 0.2))
        self.assertAlmostEqual(act.surface, 0.2, delta=0.06)


class Whole(unittest.TestCase):
    def test_two_policies_share_a_run_until_they_part(self):
        case = four.Case(breath_mm=1.5, breath_at=0.9, seed=5)
        goal = (*map(float, A), RADIUS + 0.2)

        def rider(always):
            def act(o):
                if o.time_s > 0.95:
                    return Report("handoff")
                follow = always or o.time_s < 0.45
                return Command(four.Motion(goal, 4.0, 0.0, follow=follow))

            return lambda case: act

        both, found = dict(rides=rider(True), stops=rider(False)), {}
        for done, _ in study.courses(case, both, True):
            found |= done
        alone, _ = next(study.courses(case, dict(stops=both["stops"]), True))
        same = report.steps(alone["stops"])
        self.assertEqual(report.steps(found["stops"]), same)
        self.assertNotEqual(report.steps(found["rides"]), same)
        for body, most in ((found["rides"], 0.15), (found["stops"], 1.5)):
            body = json.loads(json.dumps(body))
            self.assertEqual(body["summary"]["task"], four.TASK)
            last = body["trace"][-1]
            self.assertLess(abs(last["bone_mm"] - last["taken_mm"]), most)
            again = [order(r["command"]) for r in body["trace"][1:]]
            self.assertEqual([c.arm.follow for c in again][:5], [True] * 5)

        def line(name):
            body = {k: found[name][k] for k in ("summary", "trace", "seen")}
            seal = dict(checksum=study.digest(body))
            return report.episode(dict(body, case="p01.4", policy=name, **seal))

        lines = [line("rides"), line("stops")]
        # Nothing was cut, so there was nothing to follow and nothing to lose.
        self.assertEqual(report.summarise(lines)["rides"]["missed_mm"], None)
        rule = dict(applied=True, value=0.48, broken=False)
        lines[0]["directives"] |= dict(follow=rule, lost=dict(rule, value=0.3))
        lines[0]["peak_n"] = 2.31
        text = report.markdown(report.summarise(lines))
        self.assertIn("|`rides`|2.3 [2.3~2.3]|0.48 [0.48~0.48]|0.3 [0.3~0.3]|0|", text)

    def test_the_later_policies_turn_the_burr_until_it_has_left_the_bone(self):
        table = study.later(four.TASK)
        self.assertFalse(table.keys() & study.policies(four.TASK).keys())
        self.assertLessEqual(table.keys(), set(study.everyone()))
        # Deep in the groove, at its rim, above.
        for name, start in product(table, (-4.0, -0.2, 2.5)):
            p = table[name](None).inner
            p.surface, z, seen = 0.2, start, []
            p.o = SimpleNamespace(tip_mm=(1.2, 0.9, z))
            for command in p.out(5.5, "lift"):
                seen.append((z, command.arm.rpm))
                self.assertGreaterEqual(command.arm.target_mm[2], start)
                z = min(z + 0.65, command.arm.target_mm[2])
                p.o = SimpleNamespace(tip_mm=(1.2, 0.9, z))
            self.assertAlmostEqual(z, 5.5)
            free = RADIUS + 0.2
            self.assertTrue(all(rpm > 0.0 for z, rpm in seen if z < free))
            self.assertEqual(seen[-1][1], 0.0)

    def test_a_burr_that_hangs_in_its_groove_is_counted(self):
        def row(z, rpm, peak, goal=5.5):
            goal = None if goal is None else [1.2, 0.9, goal]
            arm = dict(target_mm=goal, speed_mm_s=6.5, rpm=0.0)
            command = dict(arm=arm)
            return dict(tip_mm=[1.2, 0.9, z], rpm=rpm, peak_n=peak, command=command)

        hangs = [row(-1.0, 0.0, 5.6)] * 12
        for trace, seconds in (
            (hangs, 1.2),
            ([*hangs, row(-0.9, 0.0, 1.0), *hangs[:5]], 1.2),  # let go in between
            ([row(-1.0, 8.0e4, 5.6)] * 12, 0.0),  # turning, so it frees itself
            ([row(-1.0, 0.0, 5.6, goal=-1.2)] * 12, 0.0),  # pressed, not pulled
            ([row(-1.0, 0.0, 5.6, goal=None)] * 12, 0.0),
        ):
            self.assertEqual(report.caught(trace), seconds)

        # At rest on a bone that lies 0.9 mm high and has moved down by 1 mm.
        rests = [dict(row(1.6, 0.0, 3.0, goal=1.5), bone_mm=-1.0, taken_mm=0.0)] * 12
        self.assertEqual(report.caught(rests, 0.9), 0.0)
        rests = [dict(row(1.6, 0.0, 3.0, goal=2.4), bone_mm=0.0, taken_mm=0.0)] * 12
        self.assertEqual(report.caught(rests, 0.9), 0.0)
        # The same place in the room is far above it when the bone goes down.
        pulls = [dict(row(-1.0, 0.0, 3.0, goal=-1.0), bone_mm=-1.0, taken_mm=0.0)] * 12
        self.assertEqual(report.caught(pulls), 1.2)


if __name__ == "__main__":
    unittest.main()
