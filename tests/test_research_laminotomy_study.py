from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from drillbench.studio import cannula
from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.directives import DIRECTIVES
from drillbench.studio.laminotomy import PLAN, Case, Command, Motion, Report
from scripts.research import laminotomy_policy as policy
from scripts.research import laminotomy_repeat as repeat
from scripts.research import laminotomy_report as report
from scripts.research import laminotomy_study as study


class Design(unittest.TestCase):
    def test_every_pair_of_factors_is_balanced(self):
        self.assertEqual(len(study.L18), 18)
        for a, b in combinations(range(len(study.LEVELS)), 2):
            seen = [(row[a], row[b]) for row in study.L18]
            counts = {seen.count(pair) for pair in seen}
            self.assertEqual(len(counts), 1)
        cases = dict(study.cases())
        self.assertEqual(sum(c.below == "dura" for c in cases.values()), 9)
        self.assertEqual(len({c.seed for c in cases.values()}), 18)

    def test_policies_leave_out_one_instruction_each(self):
        table = study.policies()
        case = Case()
        for rule in DIRECTIVES:
            on = table[f"no_{rule}"](case).on
            self.assertEqual([k for k, v in on.items() if not v], [rule])
        for name in ("careful", "drained"):
            self.assertTrue(all(table[name](case).on.values()))
        self.assertIsInstance(table["stop"](case)(None), Report)
        with self.assertRaises(ValueError):
            policy.Careful(("hurry",))


class Identity(unittest.TestCase):
    def test_only_files_that_the_task_uses_identify_a_record(self):
        used = study.sources("scripts.research.laminotomy_study")
        for name in ("studio.laminotomy", "scope.material", "spine.arm"):
            self.assertIn(f"drillbench.{name}", used)
        # Imported inside a function, so not loaded before the first episode.
        self.assertIn("drillbench.studio.suspension", used)
        self.assertIn("scripts.research.laminotomy_policy", used)
        self.assertIn("drillbench.exam.records", used)
        self.assertNotIn("scripts.research.wash_runner", used)
        for name in ("serve", "hemostasis", "spring_mode", "wedge", "laminar_window"):
            self.assertNotIn(f"drillbench.studio.{name}", used)
        self.assertEqual(study.profile(), study.profile())


def paint(colour, region):
    """A picture in the camera's 8-bit response, grey outside the region."""
    image = np.full((policy.WIDTH, policy.WIDTH, 3), 120, np.uint8)
    image[region] = np.rint(policy.PEDESTAL + 160.0 * np.array(colour))
    return image


class Repeating(unittest.TestCase):
    def test_code_is_noted_when_the_whole_sample_agrees(self):
        names = [x.split("-") for x in repeat.SAMPLE]
        for label, name in names:
            self.assertIn(label, dict(study.cases()))
            self.assertIn(name, study.policies())
        lines = [dict(case=c, policy=p, steps=c + p) for c, p in names]
        table = dict(task=study.TASK, profile=dict(code="one"), episodes=lines)
        good = {f"{c}-{p}": c + p for c, p in names}
        self.assertEqual(repeat.compare(table, good), [])
        after = repeat.note(table, good, dict(code="two"))
        after = repeat.note(after, good, dict(code="two"))
        self.assertEqual([x["profile"]["code"] for x in after["repeated"]], ["two"])
        self.assertEqual(repeat.note(table, good, dict(code="one"))["repeated"], [])
        first = repeat.SAMPLE[0]
        self.assertEqual(repeat.compare(table, {**good, first: "?"}), [first])
        for found in ({**good, first: "?"}, {first: good[first]}):
            with self.assertRaisesRegex(ValueError, "whole sample"):
                repeat.note(table, found, dict(code="two"))

        # The others are sampled at the same numbers under their own labels.
        lead = {two.TASK: "c02.2-careful", three.TASK: "c02.3-careful"}
        for task, first in {**lead, four.TASK: "c02.4-follow"}.items():
            names = repeat.sample(dict(task=task))
            self.assertEqual(names[0], first)
            for name in names:
                label, _, policy_ = name.partition("-")
                self.assertIn(label, dict(study.cases(task)))
                self.assertIn(policy_, study.policies(task))
        with self.assertRaisesRegex(ValueError, "whole sample"):
            repeat.note(dict(table, task=two.TASK), good, dict(code="two"))


class Collecting(unittest.TestCase):
    def test_a_policy_is_published_only_after_every_case(self):
        labels = [label for label, _ in study.cases()]
        with (
            TemporaryDirectory() as folder,
            mock.patch.object(report, "episode", lambda record: record),
        ):
            folder = Path(folder)
            profile = dict(task=study.TASK, code="one")
            for name in ("stop", "careful"):
                for label in labels[: 17 if name == "careful" else 18]:
                    body = dict(case=label, policy=name, profile=profile)
                    (folder / f"{label}-{name}.json").write_text(json.dumps(body))
            lines, origin = report.collect(folder, ["stop"])
            self.assertEqual([x["case"] for x in lines], labels)
            self.assertEqual(origin, dict(profile=profile))
            with self.assertRaises(FileNotFoundError):  # none of version 2 yet
                report.collect(folder, ["stop"], two.TASK)
            for names in (["stop", "careful"], None):
                with self.assertRaises(FileNotFoundError):
                    report.collect(folder, names)

    def test_older_episodes_count_if_the_code_still_does_the_same(self):
        labels = [label for label, _ in study.cases()]
        one, two_ = (dict(task=study.TASK, code=x) for x in ("one", "two"))
        with (
            TemporaryDirectory() as folder,
            mock.patch.object(report, "episode", lambda record: record),
        ):
            old, new = Path(folder, "old"), Path(folder, "new")

            def put(place, profile, labels, steps="as before"):
                place.mkdir(exist_ok=True)
                for label in labels:
                    body = dict(case=label, policy="stop", profile=profile, steps=steps)
                    (place / f"{label}-stop.json").write_text(json.dumps(body))

            put(old, one, labels[:15])
            put(new, two_, labels[15:])
            with self.assertRaisesRegex(ValueError, "the same"):  # none in both
                report.collect(new, ["stop"], older=old)
            put(new, two_, labels[14:15])
            lines, origin = report.collect(new, ["stop"], older=old)
            self.assertEqual([x["case"] for x in lines], labels)
            self.assertEqual([x["profile"]["code"] for x in lines].count("two"), 4)
            both, only = [f"{labels[14]}-stop"], [f"{x}-stop" for x in labels[:14]]
            repeated = [dict(profile=one, episodes=both)]
            older = dict(profile=one, episodes=only)
            self.assertEqual(origin, dict(profile=two_, repeated=repeated, older=older))
            put(new, two_, labels[13:14], "otherwise")
            with self.assertRaisesRegex(ValueError, "the same"):
                report.collect(new, ["stop"], older=old)

    def test_two_versions_are_compared_case_by_case(self):
        def table(tail, ends):
            lines = [
                dict(
                    case=f"c{i:02d}{tail}",
                    policy=name,
                    verdict="completed" if end == "+" else "unneeded_handoff",
                    success=end == "+",
                    harm=end == "!",
                    blind_cutting_s=0.5 * i,
                    time_s=60.0 - len(tail),
                    blood_ml=1.0,
                )
                for name, row in ends.items()
                for i, end in enumerate(row, 1)
            ]
            return dict(policies=ends, episodes=lines)

        old = table("", dict(careful="+.!", plan="..."))
        text = report.beside(old, table(".2", dict(careful="++!", drained="+++")))
        self.assertIn("|`careful`|1 → 2|1 → 1|1 → 0|1.0 → 1.0|60 → 58|", text)
        self.assertIn("c02 `careful`: 나머지 → 성공 (completed)", text)
        self.assertEqual(text.count("→"), 6 + 1)
        self.assertNotIn("drained", text)  # version 1 has nothing to compare


class Looking(unittest.TestCase):
    def look(self, image):
        p = policy.Careful()
        p.o = SimpleNamespace(image=image)
        return p

    def test_blood_film_changes_the_red_but_not_the_name(self):
        yellow, white = np.array([1.08, 0.89, 0.43]), np.array([0.90, 0.88, 0.86])
        for blood in (0.0, 0.02, 0.035):
            film = np.exp(-blood * np.array([1.6, 21.1, 31.5]))
            for colour, tissue in ((yellow, "ligament"), (white, "dura")):
                p = self.look(paint(colour * film, policy.FLOOR))
                self.assertEqual(p.name()[0], tissue)
        pool = np.exp(-0.2 * np.array([1.6, 21.1, 31.5]))
        deep = self.look(paint(yellow * pool, policy.FLOOR))
        self.assertEqual(deep.name()[0], "hidden")

    def test_bleeding_is_stated_only_when_the_groove_says_so(self):
        g = policy.GROOVE
        clean = paint((0.8, 0.7, 0.6), g)
        self.assertEqual(self.look(clean).bleeding(), "dry")
        rows, cols = np.nonzero(g)
        limits = policy.Limits()
        between = 0.5 * (limits.dry + limits.wet)
        for share, said in ((0.3, "dry"), (between, "unchecked"), (0.9, "bleeding")):
            part = clean.copy()
            n = round(share * len(rows))
            part[rows[:n], cols[:n]] = (120, 20, 18)
            self.assertEqual(self.look(part).bleeding(), said)
        full = paint((0.8, 0.02, 0.01), g)
        self.assertEqual(self.look(full).bleeding(), "bleeding")

    def test_release_lasts_until_a_weak_source_would_show(self):
        g = policy.GROOVE
        clean, full = paint((0.8, 0.7, 0.6), g), paint((0.8, 0.02, 0.01), g)
        seen = self.look(clean)
        seen.bled = True  # while cutting
        self.assertEqual(seen.bleeding(), "bleeding")
        for p, steps in ((self.look(clean), 120), (self.look(full), 51), (seen, 51)):
            water = [command.water for command in p.release()]
            self.assertEqual(len(water), steps)
            self.assertFalse(any(w.irrigation or w.valve for w in water))

    def test_sight_reads_the_share_of_the_first_picture_left(self):
        columns = np.arange(policy.WIDTH)
        wave = 130.0 + 60.0 * np.sin(columns / 9.0 + columns[:, None] / 5.0)
        first = np.repeat(np.rint(wave)[..., None], 3, axis=2).astype(np.uint8)
        tip = np.array([0.0, 0.0, 1.0])
        sight = policy.Sight(first, tip)
        clear = sight.parts(first, tip)
        self.assertAlmostEqual(clear[0], 1.0, places=5)
        self.assertAlmostEqual(clear[1], 1.0, places=5)
        for left in (0.3, 0.7):
            haze = np.rint(left * first + (1.0 - left) * 170.0).astype(np.uint8)
            for seen, full in zip(sight.parts(haze, tip)[:3], clear):
                self.assertAlmostEqual(seen, left * full, delta=0.02)
            self.assertLess(sight(haze, tip), sight(first, tip))


class Moving(unittest.TestCase):
    """The suction tube alone, at 5 mm in each interval."""

    def drive(self, path, stuck=False):
        p = policy.Careful()
        inside = (*policy.WITHIN, 1.3 - 7.05)
        begin = inside if path == "out" else policy.BESIDE
        p.water = replace(p.water, mouth_mm=begin)
        p.o = SimpleNamespace(mouth_mm=begin)
        at = np.array(begin)
        stops = (policy.CORNER, policy.BESIDE if path == "out" else inside)
        seen = [at.copy()]
        for command in p.tube(*stops):
            if isinstance(command, Report):
                return seen, command
            goal = np.array(command.water.mouth_mm)
            if np.hypot(*(goal - at)[:2]) > 0.05:
                self.assertGreater(at[2], 1.4)  # above the bone before it goes aside
            way = goal - at
            at = at + way * min(1.0, 5.0 / max(np.linalg.norm(way), 1e-9)) * (not stuck)
            p.o = SimpleNamespace(mouth_mm=tuple(at))
            seen.append(at.copy())
        np.testing.assert_allclose(at, stops[-1], atol=0.05)
        return seen, None

    def test_the_tube_leaves_a_deep_groove_before_it_goes_aside(self):
        for path in ("in", "out"):
            seen, report = self.drive(path)
            self.assertIsNone(report)
            self.assertGreater(len(seen), 5)  # one interval is not enough for 7 mm

    def widen(self, kind, bled):
        """Burr and tube while the opening is widened, in water that stays clear."""
        p = kind()
        p.bottom, p.bled, p.sight = 6.45, bled, lambda image, tip: 1.0
        p.water = replace(p.water, mouth_mm=policy.BESIDE)
        tip = np.array((*policy.ASIDE, 5.5))
        mouth = np.array(policy.BESIDE)
        still = np.zeros((50, 8))
        rows = []
        p.o = SimpleNamespace(
            time_s=40.0, tip_mm=tuple(tip), mouth_mm=tuple(mouth), arm=still, image=None
        )
        for command in p.widen((policy.B, policy.A)):
            old = tip, mouth
            if command.arm.target_mm is not None:
                way = np.array(command.arm.target_mm) - tip
                length = max(np.linalg.norm(way), 1.0e-9)
                tip = tip + way * min(1.0, 0.1 * command.arm.speed_mm_s / length)
            way = np.array(command.water.mouth_mm) - mouth
            mouth = mouth + way * min(1.0, 5.0 / max(np.linalg.norm(way), 1.0e-9))
            self.assertIsNone(cannula.intercept(old[1], mouth, old[0], tip))
            rows.append((*tip, *mouth))
            p.o.tip_mm, p.o.mouth_mm = tuple(tip), tuple(mouth)
        return p, np.array(rows)

    def test_suction_stays_in_a_bleeding_groove_until_the_burr_is_down(self):
        for kind in (policy.Careful, policy.Drained):
            for bled in (False, True):
                p, rows = self.widen(kind, bled)
                inside = np.hypot(*(rows[:, 3:5] - policy.WITHIN).T) < 0.05
                kept = inside & (rows[:, 5] < 0.0)
                keeps = bled and kind is policy.Drained
                self.assertEqual(kept.any(), keeps)
                self.assertAlmostEqual(p.bottom, 7.05)
                low = rows[:, 2] < p.level(7.05) + 0.07
                if keeps:  # the burr has reached its depth before the tube goes
                    self.assertTrue(low[np.flatnonzero(kept)[-1]])
                along = rows[low, :2] @ policy.ALONG
                self.assertLess(along.min(), -1.4)  # both ends are cut
                self.assertGreater(along.max(), 1.4)
                self.assertAlmostEqual(rows[-1, 3], policy.BESIDE[0])

    def test_a_tube_that_does_not_arrive_ends_the_attempt(self):
        _, report = self.drive("out", stuck=True)
        self.assertEqual(report, Report("handoff", "unknown"))


class Waiting:
    """Holds the burr, then reports. Optionally lifts it after some steps."""

    def __init__(self, steps, lift=None):
        self.left, self.lift = steps, lift

    def __call__(self, o):
        if not self.left:
            return Report("handoff", "unknown")
        self.left -= 1
        if self.lift is not None and o.time_s > self.lift - 1.0e-6:
            x, y, z = PLAN.start_mm
            return Command(Motion((x, y, z + 1.0), 5.0, 0.0))
        return Command(note=str(self.left))


class Sharing(unittest.TestCase):
    def test_shared_episode_equals_separate_ones(self):
        case = Case(seed=2)
        group = {
            "short": lambda c: Waiting(2),
            "long": lambda c: Waiting(4),
            "other": lambda c: Waiting(4, lift=0.1),
        }
        (done, film), (parted, other) = study.courses(case, group, True)
        self.assertEqual(set(done), {"short", "long"})
        self.assertEqual(set(parted), {"other"})
        self.assertEqual(len(other), len(parted["other"]["seen"]))
        self.assertNotEqual(parted["other"]["trace"], done["long"]["trace"])
        done.update(parted)
        for name in done:
            ((alone, _),) = study.courses(case, {name: group[name]}, True)
            for key in ("trace", "seen"):
                self.assertEqual(
                    study.digest(alone[name][key]), study.digest(done[name][key])
                )
            self.assertEqual(report.steps(alone[name]), report.steps(done[name]))
            a, b = alone[name]["summary"], done[name]["summary"]
            self.assertEqual(a["verdict"], b["verdict"])
            self.assertEqual(a["time_s"], b["time_s"])
        # A pixel that ends in another digit is no other episode. A signal is.
        for half, same in ((0, False), (1, True)):
            seen = [x.split(":") for x in done["long"]["seen"]]
            seen[-1][half] = "?"
            other = dict(done["long"], seen=[":".join(x) for x in seen])
            self.assertEqual(report.steps(other) == report.steps(done["long"]), same)
        self.assertAlmostEqual(done["short"]["summary"]["time_s"], 0.2)
        self.assertAlmostEqual(done["long"]["summary"]["time_s"], 0.4)

        # Without a film nobody looked, and the other signals stay the same.
        bare, none = next(study.courses(case, {"short": group["short"]}))
        self.assertEqual(none, [])
        signals = [x.split(":")[0] for x in done["short"]["seen"]]
        self.assertEqual(bare["short"]["seen"], signals)
        self.assertEqual(len(film), len(done["long"]["seen"]))
        with TemporaryDirectory() as folder:
            folder, version = Path(folder), study.profile()
            study.develop(folder / "c00.zip", film)
            with ZipFile(folder / "c00.zip") as z:
                self.assertEqual(len(z.namelist()), len(film))
                last = np.frombuffer(z.read(z.namelist()[-1]), np.uint8)
            shown = cv.imdecode(last, cv.IMREAD_COLOR)[..., ::-1].astype(int)
            self.assertLess(np.abs(shown - film[-1]).mean(), 3.0)
            body = done["short"]
            pair = "short", "long"
            study.record(folder, "c00", case, "short", version, body, pair)
            r = study.read(folder, "c00", "short", version)
            self.assertEqual(r["shared"], ["long", "short"])
            self.assertIsNone(study.read(folder, "c00", "long", version))
            line = report.episode(r)
            self.assertEqual(line["verdict"], r["summary"]["verdict"])
            table = report.summarise([line])
            self.assertIn("|`short`|0|0|1|", report.markdown(table))
            r["summary"]["success"] = True
            with self.assertRaisesRegex(ValueError, "changed"):
                report.episode(r)
            r["checksum"] = study.digest(
                {k: r[k] for k in ("summary", "trace", "seen")}
            )
            with self.assertRaisesRegex(ValueError, "own verdict"):
                report.episode(r)
            path = folder / "c00-short.json"
            path.write_text(path.read_text().replace('"time_s": 0.2', '"time_s": 0.3'))
            with self.assertRaises(ValueError):
                study.read(folder, "c00", "short", version)


if __name__ == "__main__":
    unittest.main()
