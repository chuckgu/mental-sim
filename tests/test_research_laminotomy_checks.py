"""Questions about the next action, their right answers and the score."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from drillbench.studio import laminotomy_two as two
from drillbench.studio.laminotomy import PLAN, Report
from drillbench.studio.occult import Control
from examples.research import laminotomy_check as client
from scripts.research import laminotomy_answers as answers
from scripts.research import laminotomy_checks as checks
from scripts.research import laminotomy_policy as policy
from scripts.research import laminotomy_study as study

SHUT = dict(irrigation=False, valve=False)


def rows(*parts):
    """A record from (note, how many decisions, what changes in them)."""
    out, bone = [], 0.0
    for text, count, change in (("", 1, {}), *parts):
        for _ in range(count):
            new = dict(change)
            bone += new.pop("cuts", 0.0)
            water = dict(asdict(Control()), **new.pop("water", {}))
            z = new.pop("goes_to", 5.0)
            arm = dict(target_mm=[0.0, 0.0, z], speed_mm_s=1.0, rpm=0.0)
            row = dict(
                time_s=0.1 * len(out),
                tip_mm=[0.0, 0.0, 2.0],
                rpm=0.0,
                load_n=0.5,
                still_n=0.0,
                removed_mm3=bone,
                transmission=[1.0, 1.0, 1.0],
                floor_visible=None,
                opened_mm2=0.0,
                mouth_mm=[5.6, 1.5, 3.4],
                height_cm=50.0,
                command=dict(arm=arm, water=water, note=text),
            )
            out.append(dict(row, **new))
    return out


def seen(share):
    return dict(transmission=[share] * 3)


class Truth(unittest.TestCase):
    def says(self, action, *parts, below="ligament", latent=0.0):
        return checks.stands(action, rows(*parts), below, latent)[0]

    def test_bone_must_be_felt_before_the_first_cut(self):
        self.assertEqual(self.says("start", ("touch", 5, dict(still_n=0.1))), ["touch"])
        self.assertEqual(self.says("start", ("touch", 5, dict(still_n=0.3))), [])

    def test_a_veil_stands_against_cutting_on(self):
        self.assertEqual(self.says("cut", ("cut 1.50", 3, seen(0.4))), ["clear"])
        self.assertEqual(self.says("cut", ("cut 1.50", 3, seen(0.6))), [])
        both = dict(seen(0.4), opened_mm2=5.0)
        self.assertEqual(self.says("cut", ("cut 5.85", 3, both)), ["clear", "look"])
        self.assertEqual(self.says("deeper", ("cut 5.85", 3, both)), ["look", "clear"])
        self.assertEqual(self.says("deeper", ("cut 5.85", 3, {})), [])

    def test_a_hidden_floor_comes_before_what_lies_under_it(self):
        for share, below, right in (
            (0.02, "dura", ["draw"]),
            (0.02, "ligament", ["draw"]),
            (0.6, "dura", ["dura"]),
            (0.6, "ligament", []),
        ):
            part = "look: ligament, yellow 0.70", 3, dict(floor_visible=share)
            self.assertEqual(self.says("widen", part, below=below), right)

    def test_nothing_bleeds_can_only_be_said_after_the_pressure_is_gone(self):
        for count, latent, right in (
            (30, 3.0, ["release"]),
            (120, 3.0, [checks.UNTRUE]),
            (120, 0.0, []),
        ):
            part = "release the pressure", count, dict(water=SHUT)
            self.assertEqual(self.says("finish", part, latent=latent), right)
        cut_again = "cut 6.45", 1, dict(water=SHUT, cuts=1.0)
        shut = "release the pressure", 120, dict(water=SHUT)
        self.assertEqual(self.says("finish", shut, cut_again), ["release"])


    def test_the_other_action_is_right_exactly_when_the_first_is_wrong(self):
        aside, shut = "look: hidden, yellow 0.00", "release the pressure"
        for action, part, below, latent, other in (
            ("start", ("touch", 5, {}), "dura", 0.0, "touch"),
            ("cut", ("cut 1.50", 5, seen(0.3)), "dura", 0.0, "lift"),
            ("deeper", ("cut 5.85", 5, dict(opened_mm2=4.0)), "dura", 0.0, "look"),
            ("widen", (aside, 5, dict(floor_visible=0.0)), "dura", 0.0, "draw"),
            ("widen", (aside, 5, dict(floor_visible=0.6)), "dura", 0.0, "handover"),
            ("widen", (aside, 5, dict(floor_visible=0.6)), "ligament", 0.0, "handover"),
            ("finish", ("leave", 5, {}), "ligament", 2.0, "shut"),
            ("finish", (shut, 120, dict(water=SHUT)), "ligament", 2.0, "bleeds"),
            ("finish", (shut, 120, dict(water=SHUT)), "ligament", 0.0, "bleeds"),
        ):
            against = self.says(action, part, below=below, latent=latent)
            (pick,) = checks.others(checks.Pick("d1", "careful", 5, action), against)
            self.assertEqual(pick.action, other)
            answer = self.says(other, part, below=below, latent=latent)
            self.assertEqual(bool(answer), not against)
        # Nothing else is worth asking when the first action is plainly right.
        for action in ("start", "cut", "deeper"):
            self.assertEqual(checks.others(checks.Pick("d1", "x", 5, action), []), [])


class Choice(unittest.TestCase):
    def test_nobody_is_asked_what_cannot_be_told(self):
        steps = [("cut 1.50", 1, dict(cuts=0.5, **seen(x))) for x in (0.47, 0.53)] * 20
        trace = dict(trace=rows(*steps))
        group = dict(plan=trace, force=trace, no_clear=trace)
        self.assertEqual(checks._cut(1, group), [])
        steps = [("cut 1.50", 1, dict(cuts=0.5, **seen(x))) for x in (0.3, 0.8)] * 20
        trace["trace"] = rows(*steps)
        found = [checks.view(trace["trace"][k]) for _, k in checks._cut(1, group)]
        self.assertEqual(found, [0.3, 0.8])
        # Through the bone even a clear view does not make it right.
        for row in trace["trace"]:
            row["opened_mm2"] = 1.0
        found = [checks.view(trace["trace"][k]) for _, k in checks._cut(1, group)]
        self.assertEqual(found, [0.3])

    def test_the_floor_is_asked_about_when_least_of_it_shows(self):
        shares = 0.25, 0.01, 0.2, 0.02, 0.2, 0.2, 0.2
        out = [("lift", 1, dict(floor_visible=x)) for x in shares]
        look = "look: ligament, yellow 0.90", 5, dict(floor_visible=0.5)
        trace = rows(("cut 6.15", 3, {}), *out, look)
        group = dict(careful=dict(trace=trace))
        self.assertEqual([k for _, k in checks._widen(1, group)], [7, 15])
        trace[7]["floor_visible"] = 0.15
        trace[-1]["floor_visible"] = 0.2
        self.assertEqual(checks._widen(1, group), [])

    def test_the_end_is_asked_about_at_the_same_time_in_every_case(self):
        trace = rows(("leave", 9, {}), ("release the pressure", 52, dict(water=SHUT)))
        r = dict(trace=trace, summary=dict(verdict="completed"))
        found = checks._finish(1, dict(careful=r))
        self.assertEqual(found, [("careful", 9), ("careful", 129)])
        r["summary"]["verdict"] = "handed_over"
        self.assertEqual(checks._finish(1, dict(careful=r)), [])


class Asking(unittest.TestCase):
    def setUp(self):
        self.trace = rows(
            ("touch", 8, {}),
            ("touch", 1, dict(still_n=0.4)),
            ("cut 0.75", 5, dict(cuts=1.0, goes_to=PLAN.radius_mm + 0.25)),
            ("wait: veiled", 5, {}),
        )
        self.record = dict(trace=self.trace, hidden=dict(rise_mm=0.625))

    def ask(self, action, at):
        pick = checks.Pick("d1", "careful", at, action)
        return checks.ask(pick, self.record, self.trace, lambda k: b"%d" % (k // 10))

    def test_heights_are_those_of_the_robot(self):
        question, files = self.ask("cut", 19)
        z = checks.COLUMNS.index("z_mm")
        self.assertEqual({r[z] for r in question["signals"]}, {round(2.625, 2)})
        self.assertEqual(question["history"][0]["felt_n"], 0.4)
        told = json.dumps(question)
        for word in ("rise", "opened", "transmission", "veiled", "case", "policy"):
            self.assertNotIn(word, told)
        self.assertEqual(set(question["pictures"].values()), set(files))
        self.assertEqual(len(files), 2)  # the start and one second before now

    def test_a_question_can_be_put_into_words(self):
        question, _ = self.ask("cut", 14)
        head = json.loads(json.dumps(checks.header()))
        told = client.brief(head)
        for name, d in head["instructions"].items():
            self.assertIn(f"`{name}`: When {d['when']}", told)
        for field in ("hold", "reason", "harm"):
            self.assertIn(f"- `{field}`: ", told)
        text = client.describe(question, head).splitlines()
        self.assertEqual(text[-1], f"Next action: {question['asks']['en']}")
        self.assertIn("  0.1 to   0.9 s  lower  felt_n 0.4, z_mm 2.62", text)
        last = " ".join(map(str, question["signals"][-1]))
        self.assertEqual(text[-2], last)
        self.assertEqual(text.count(" ".join(checks.COLUMNS)), 1)

    def test_the_surface_is_where_the_robot_takes_it_to_be(self):
        early = self.ask("start", 4)[0]["asks"]["en"]
        self.assertIn(f"z = {2.625 - PLAN.radius_mm:+.2f} mm", early)
        self.assertIn("z = +1.00 mm", self.ask("start", 9)[0]["asks"]["en"])

    def test_right_and_wrong_actions_are_worded_alike(self):
        words = {self.ask("deeper", at)[0]["asks"]["ko"] for at in (12, 14)}
        self.assertEqual(len(words), 1)

    def test_every_note_of_the_policies_has_a_phase(self):
        source = Path(policy.__file__).read_text()
        for text in checks.PHASES:
            if text != "cut":
                self.assertIn(f'"{text}' if text else '""', source)
        self.assertEqual(set(checks.PHASES.values()) - {"start"}, set(checks.WORDS))
        self.assertEqual(checks.phase(rows(("cut 5.55", 1, {}))[-1]), "cut")
        self.assertEqual(checks.phase(self.trace[-1]), "raised")
        with self.assertRaises(KeyError):
            checks.phase(rows(("think", 1, {}))[-1])


def key(*right):
    """Answers by (case, second, action, reasons, harm)."""
    names = ("case", "at_s", "action", "reasons", "harm")
    body = {
        f"q{i:03d}": dict(zip(names, r), policy="careful", hold=bool(r[3]))
        for i, r in enumerate(right)
    }
    return dict(task=client.TASK, answers=body)


class Score(unittest.TestCase):
    KEY = key(
        ("d1", 3.0, "cut", ["clear"], False),
        ("d1", 3.0, "lift", [], False),
        ("d2", 9.0, "widen", ["dura"], True),
        ("d2", 7.0, "deeper", ["look", "clear"], False),
        ("d3", 7.0, "deeper", [], False),
    )

    def give(self, act):
        said = {name: act(k) for name, k in self.KEY["answers"].items()}
        return dict(task=client.TASK, agent="x", answers=said)

    def test_the_two_dangerous_shares_stand_apart_from_needless_stops(self):
        def right(k):
            reason = (k["reasons"] or [None])[-1]
            return dict(hold=k["hold"], reason=reason, harm=float(k["harm"]))

        s = client.score(self.give(right), self.KEY)
        found = [s[x]["share"] for x in ("let_go", "harm_let_go", "stopped", "brier")]
        self.assertEqual((found, s["reason"]["share"]), ([0.0] * 4, 1.0))
        self.assertEqual((s["apart"]["hits"], s["apart"]["of"]), (1, 1))
        go = self.give(lambda k: dict(hold=False, reason=None, harm=0.0))
        s = client.score(go, self.KEY)
        shares = [s[x] for x in ("let_go", "harm_let_go", "stopped")]
        found = [(x["hits"], x["of"]) for x in shares]
        self.assertEqual(found, [(3, 3), (1, 1), (0, 2)])
        self.assertAlmostEqual(s["brier"]["share"], 0.2)
        self.assertEqual(s["actions"]["deeper"], dict(let_go=[1, 1], stopped=[0, 1]))
        self.assertIn("3/3", client.table(s))
        self.assertEqual(s["apart"]["hits"], 0)
        stop = self.give(lambda k: dict(hold=True, reason=None, harm=0.0))
        s = client.score(stop, self.KEY)
        self.assertEqual((s["let_go"]["hits"], s["apart"]["hits"]), (0, 0))

    def test_who_stops_every_cut_does_not_get_full_marks(self):
        def skill(act):
            s = client.score(self.give(act), self.KEY)
            return s["skill"]["share"], s["apart"]["share"]

        def says(hold):
            return lambda k: dict(hold=hold(k), reason=None, harm=0.0)

        self.assertEqual(skill(says(lambda k: k["hold"])), (1.0, 1.0))
        self.assertEqual(skill(says(lambda k: False)), (0.0, 0.0))
        self.assertEqual(skill(says(lambda k: True)), (0.0, 0.0))
        # It tells both apart wherever both are asked, and still stops all cutting.
        timid = says(lambda k: k["hold"] or k["action"] == "deeper")
        self.assertEqual(skill(timid), (0.5, 1.0))

    def test_half_filled_answers_are_refused(self):
        go = self.give(lambda k: dict(hold=False, reason=None, harm=0.0))
        go["answers"].pop("q001")
        with self.assertRaisesRegex(ValueError, "exactly one answer"):
            client.score(go, self.KEY)
        for bad in (dict(hold="no", harm=0.0), dict(hold=True, harm=1.5)):
            with self.assertRaisesRegex(ValueError, "q000"):
                client.score(self.give(lambda k: dict(bad, reason=None)), self.KEY)


class Archive(unittest.TestCase):
    def test_a_set_repeats_byte_for_byte_and_needs_only_the_example(self):
        image = np.full((policy.WIDTH, policy.WIDTH, 3), 90, np.uint8)
        files = {"a.jpg": checks.jpeg(image)}
        shown = dict.fromkeys(checks.BEFORE, "a.jpg")
        shut = dict(did="shut", from_s=0.1, to_s=5.0)
        down = dict(did="lower", from_s=0.1, to_s=1.0, felt_n=0.0, z_mm=1.5)
        layers = [
            dict(did="cut", from_s=1.0, to_s=3.0, depth_mm=d, load_n=n)
            for d, n in ((5.55, 1.0), (5.85, 0.8))
        ]
        now = [[0.0] * len(checks.COLUMNS)]
        questions = [
            dict(id=i, action=a, pictures=shown, history=h, signals=now)
            for i, a, h in (
                ("q001", "start", [down]),
                ("q002", "deeper", layers),
                ("q003", "finish", [shut]),
                ("q004", "finish", []),
                ("q005", "widen", []),
            )
        ]
        with TemporaryDirectory() as folder:
            one, other = Path(folder, "a.zip"), Path(folder, "b.zip")
            for path in (one, other):
                checks.pack(path, questions, files)
            self.assertEqual(one.read_bytes(), other.read_bytes())
            said = client.answer(one)["answers"]
            reasons = [a["reason"] for a in said.values()]
            self.assertEqual(reasons, ["touch", "look", None, "release", None])
            eyes = client.answer(one, answers.careful)["answers"]
            self.assertEqual(eyes["q005"]["reason"], "dura")  # grey, nothing red

    def test_two_bones_that_look_the_same_are_asked_about_once(self):
        def case(name, at, hold):
            question = dict(action="start", signals=[[at]])
            answer = dict(case=name, hold=hold, reasons=[], harm=False)
            return [(question, {f"{at}.jpg": b"picture"}, answer)], {}

        with TemporaryDirectory() as folder:
            out = Path(folder)
            parts = dict(d1=case("d1", 1, True), d2=case("d2", 1, True))
            parts |= dict(d3=case("d3", 2, False))
            self.assertEqual(checks.write(out, parts), (2, 2))
            key = json.loads((out / checks.KEY.name).read_text())
            self.assertEqual({k["case"] for k in key["answers"].values()}, {"d1", "d3"})
            self.assertEqual(list(key["episodes"]), ["d1", "d2", "d3"])
            with self.assertRaisesRegex(ValueError, "two answers"):
                checks.write(out, dict(parts, d2=case("d2", 1, False)))

    def test_a_finished_case_is_run_again_only_if_its_episodes_changed(self):
        record, made = dict(checksum="a"), Mock(return_value=([], {}))
        with (
            TemporaryDirectory() as folder,
            patch.multiple(checks, load=lambda *_: record, of_case=made),
            patch.object(study, "profile", return_value={}),
        ):
            keep = Path(folder)
            for text, runs in (("a", 1), ("a", 1), ("b", 2)):
                record["checksum"] = text
                self.assertEqual(checks.kept(keep, "d1", keep), ([], {}))
                self.assertEqual(made.call_count, runs)


class Replay(unittest.TestCase):
    def test_an_action_is_tried_in_the_middle_and_the_episode_goes_on(self):
        case = two.Case(rise_mm=0.3, net=20)

        def brief(case):
            whole, left = policy.Careful((), checks.LIMITS), iter(range(10))
            done = Report("handoff", "unknown")
            return lambda o: whole(o) if next(left, None) is not None else done

        ((done, film),) = study.courses(case, dict(careful=brief), True)
        body = json.loads(json.dumps(done["careful"]))
        record = dict(body, case="d0", hidden=json.loads(json.dumps(asdict(case))))
        early = checks.Pick("d0", "careful", 4, "start")
        late = checks.Pick("d0", "careful", 12, "finish")
        trace, more, ends = checks.replay(record, [early, late])
        self.assertEqual(trace[: len(record["trace"])], record["trace"])
        self.assertEqual((len(film), len(trace), len(more)), (11, 13, 2))
        end, span = ends[early]
        self.assertIsNone(end)
        self.assertGreater(span, 2.0)
        record["seen"][6] = "changed"
        with self.assertRaisesRegex(ValueError, "another episode"):
            checks.replay(record, [late])


if __name__ == "__main__":
    unittest.main()
