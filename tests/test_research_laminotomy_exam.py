"""A ranked round: new patients from a key, one try each, and a result to check."""

from copy import deepcopy
from dataclasses import asdict
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import numpy as np

from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.evaluation import Evaluation
from drillbench.studio.laminotomies import TASKS
from drillbench.studio.laminotomy import TASK
from examples.research import laminotomy as client
from scripts.research import laminotomy_exam as exam
from scripts.research import laminotomy_report as report
from scripts.research import laminotomy_study as study
from scripts.research.laminotomy_film import again


HANDOVER = dict(outcome="handoff", tissue="unknown", bleeding="unchecked")
SUCTION = dict(mouth_mm=[1.75, -2.43, 0.8], valve=False, vacuum_mmhg=-80.0)


class Published(unittest.TestCase):
    folder = Path(exam.__file__).parents[2] / "benchmarks"

    def test_all_four_public_tables_match_the_corrected_referee(self):
        for version, count in enumerate((126, 216, 120, 126), start=1):
            suffix = f"-{version}" if version > 1 else ""
            data = json.loads((self.folder / f"laminotomy{suffix}.json").read_text())
            task = data["task"]
            rows = data["episodes"]
            self.assertEqual(task, f"l4-laminotomy/{version}")
            self.assertEqual(len(rows), count)
            self.assertEqual(report.summarise(rows), data["policies"])
            for row in rows:
                case = data["cases"][row["case"]]
                end = "report" if row["report"] else row["verdict"]
                facts = dict(row, below=case["below"], end=end)
                with self.subTest(task=task, case=row["case"], policy=row["policy"]):
                    for key, value in TASKS[task].judge(facts).items():
                        self.assertEqual(value, row[key], key)

    def test_the_first_round_keeps_its_sealed_result_and_the_documented_correction(
        self,
    ):
        body = json.loads((self.folder / "round-1.json").read_text())
        rows, cases = body["episodes"], body["cases"]
        self.assertEqual(report.summarise(rows), body["policies"])
        self.assertEqual(
            exam.standings(rows, body["lost"], len(cases)), body["standings"]
        )
        uncertain, changed = [], []
        variants = [[], []]
        for row in rows:
            below = cases[row["case"]]["below"]
            end = "report" if row["report"] else row["verdict"]
            # The first round predates shown_mm2. If no hole is through,
            # the last thin layer can still be transparent to the camera.
            pair = []
            for revised, visible in zip(variants, (0.0, 1.0), strict=True):
                facts = dict(
                    row, end=end, below=below, shown_mm2=row["opened_mm2"] or visible
                )
                result = TASKS[body["task"]].judge(facts)
                pair.append(result)
                revised.append(dict(row, **result))
            label = row["case"], row["policy"]
            if pair[0] != pair[1]:
                uncertain.append(label)
            elif any(row[k] != v for k, v in pair[0].items()):
                changed.append(label)
        self.assertEqual(uncertain, [("x07.4", "still")])
        self.assertCountEqual(
            changed, [(f"x{i:02d}.4", "force") for i in (1, 5, 14, 16, 19, 31)]
        )
        for revised in variants:
            board = exam.standings(revised, body["lost"], len(cases))
            self.assertEqual(
                [(r["agent"], r["rank"]) for r in board],
                [(r["agent"], r["rank"]) for r in body["standings"]],
            )

    def test_a_round_still_fits_its_key_when_the_code_has_moved_on(self):
        path = Path(exam.__file__).parents[2] / "benchmarks/round-1.json"
        body = json.loads(path.read_text())
        self.assertEqual(exam.check(body), 256)
        body["key"] = body["key"][::-1]
        with self.assertRaisesRegex(ValueError, "seal"):
            exam.check(body)


class Draw(unittest.TestCase):
    def test_the_key_alone_decides_the_patients(self):
        for task in TASKS:
            with self.subTest(task):
                one = dict(exam.patients(task, 18, "a key"))
                self.assertEqual(one, dict(exam.patients(task, 18, "a key")))
                other = dict(exam.patients(task, 18, "another"))
                self.assertEqual(one.keys(), other.keys())
                known = dict(study.cases(task))
                self.assertFalse(one.keys() & known.keys())
                mine = set(map(repr, one.values()))
                self.assertEqual(len(mine), 18)
                for others in (other, known):
                    self.assertFalse(mine & set(map(repr, others.values())))

    def test_every_part_of_a_range_is_used_once(self):
        cases = [c for _, c in exam.patients(two.TASK, 18, "a key")]
        for k, rise in enumerate(sorted(c.rise_mm for c in cases)):
            self.assertTrue(k - 0.01 < (rise + 0.9) / 0.1 < k + 1.01, (k, rise))
        self.assertEqual(sum(c.below == "dura" for c in cases), 9)
        self.assertEqual(sum(not c.lesion.vein for c in cases), 6)
        self.assertGreater(len({c.net for c in cases}), 14)
        self.assertEqual(len({c.seed for c in cases}), 18)
        veins = [c.lesion.pressure_mmhg for c in cases if c.lesion.vein]
        self.assertTrue(8.3 <= min(veins) < 10.0 and 40.0 < max(veins) <= 49.1)
        waxed = [c for _, c in exam.patients(three.TASK, 15, "a key")]
        self.assertEqual({c.below for c in waxed}, {"ligament"})
        self.assertEqual(sum(not c.lesion.vein for c in waxed), 3)

    def test_no_two_hidden_values_run_together(self):
        for task, (_, ranges) in exam.RANGES.items():
            for key in ("a key", "another", "a third"):
                with self.subTest(task, key=key):
                    found = np.array(list(exam.orders(key, ranges, 18).values()))
                    np.testing.assert_array_equal(
                        np.sort(found), [range(-17, 18, 2)] * len(ranges)
                    )
                    shared = np.corrcoef(found) - np.eye(len(ranges))
                    self.assertLess(np.abs(shared).max(), 0.4)

    def test_the_seal_fixes_task_number_and_key(self):
        seals = {
            exam.seal(dict(format="", task=t, patients=n, word_from=w), k)
            for t, n, w, k in product(TASKS, (17, 18), ("", "a lottery"), "ab")
        }
        self.assertEqual(len(seals), 2 * 2 * 2 * len(TASKS))


def line(case, policy, success=False, harm=False, time_s=30.0):
    return dict(
        case=case,
        policy=policy,
        success=success,
        harm=harm,
        time_s=time_s,
        directives=dict(look=dict(broken=harm)),
    )


class Ranking(unittest.TestCase):
    def test_a_harmed_patient_takes_away_a_helped_one(self):
        lines = []
        for k in range(8):
            lines += [
                line(f"x{k}", "rash", harm=k < 3),
                line(f"x{k}", "idle"),
                line(f"x{k}", "bold", success=k < 6, harm=k >= 6),
                line(f"x{k}", "good", success=k < 7),
            ]
        rows = exam.standings(lines, {}, 8)
        self.assertEqual([r["agent"] for r in rows], ["good", "bold", "idle", "rash"])
        self.assertEqual([r["score"] for r in rows], [7 / 8, 4 / 8, 0.0, -3 / 8])
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3, 4])

    def test_equal_scores_share_a_rank_unless_one_did_less_harm(self):
        labels = "x01", "x02", "x03", "x04"
        same = [line(x, name, success=x < "x03") for name in ("b", "a") for x in labels]
        rough = [line(x, "c", success=x < "x04", harm=x == "x04") for x in labels]
        rows = exam.standings([*rough, *same], {}, 4)
        ranks = [(r["agent"], r["rank"]) for r in rows]
        self.assertEqual(ranks, [("a", 1), ("b", 1), ("c", 3)])

    def test_a_patient_left_half_way_counts_and_an_unmet_one_forbids_a_rank(self):
        met = [line("x01", "lab", success=True)]
        (row,) = exam.standings(met, dict(lab=["x02"]), 2)
        self.assertEqual((row["rank"], row["score"], row["lost"]), (1, 0.5, 1))
        (row,) = exam.standings(met, {}, 2)
        self.assertEqual((row["rank"], row["met"]), (None, 1))
        self.assertIn("1/2", exam.markdown([row], 2))

    def test_luck_is_exact(self):
        self.assertEqual(exam.luck([1] * 5, [0] * 5), 2 / 2**5)
        self.assertEqual(exam.luck([1, 0, 1], [1, 0, 1]), 1.0)
        # One harmed where the other helped, against four that only one helped.
        signs = np.array(np.meshgrid(*[[-1, 1]] * 5)).reshape(5, -1)
        sums = np.abs(np.array([1, 1, 1, 1, -2]) @ signs)
        by_hand = np.mean(sums >= 2)
        self.assertEqual(exam.luck([1, 1, 1, 1, -1], [0, 0, 0, 0, 1]), by_hand)


def visit(play, agent, leave=None, after=0):
    """An outside policy hands everyone over at once. It breaks off with the patient
    `leave`, after that many commands."""
    ask, say = os.pipe(), os.pipe()
    wrong, heard = [], []

    def simulate():
        with os.fdopen(say[1], "wb") as out:
            try:
                play.play(agent, fd=ask[0], output=out, timeout=60.0)
            except (ValueError, EOFError, OSError) as fault:
                wrong.append(str(fault))

    thread = Thread(target=simulate)
    thread.start()
    answers = os.fdopen(ask[1], "wb")
    with os.fdopen(say[0], "rb") as source:
        for raw in source:
            m = json.loads(raw)
            heard.append(m)
            if m["type"] == "observe":
                said = dict(id=m["id"], report=HANDOVER)
                if m["episode"] == leave:
                    if after == 0:
                        answers.close()
                        continue
                    after -= 1
                    arm = dict(target_mm=m["obs"]["tip_mm"], speed_mm_s=1.0, rpm=0.0)
                    water = dict(heard[0]["water"], **SUCTION)
                    said = dict(id=m["id"], arm=arm, water=water)
                answers.write(json.dumps(said).encode() + b"\n")
                answers.flush()
    thread.join()
    if not answers.closed:
        answers.close()
    os.close(ask[0])
    return heard, wrong


class Round(unittest.TestCase):
    def test_every_version_has_policies_to_compare_with(self):
        for task in TASKS:
            known = study.policies(task)
            with self.subTest(task):
                self.assertGreaterEqual(sum(n in known for n in exam.REFERENCES), 3)

    def test_a_round_from_the_key_to_the_check(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "round"
            notice = exam.new(folder, TASK, 3)
            self.assertNotIn("key", notice)
            self.assertEqual((folder / "key.txt").stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                exam.new(folder, TASK, 3)
            play = exam.Round(folder)

            # To connect and to leave without an answer costs nothing.
            heard, wrong = visit(play, "lab-v1", leave=0)
            self.assertEqual((heard[0]["episodes"], len(wrong)), (3, 1))
            self.assertEqual(play.ranking(), [])
            # It breaks off with the second patient, who is not offered again.
            heard, wrong = visit(play, "lab-v1", leave=1, after=1)
            self.assertEqual((heard[0]["episodes"], len(wrong)), (3, 1))
            self.assertFalse([m for m in heard if m["type"] == "complete"])
            (row,) = play.ranking()
            self.assertEqual((row["met"], row["lost"], row["rank"]), (2, 1, None))
            heard, wrong = visit(play, "lab-v1")
            self.assertEqual((heard[0]["episodes"], wrong), (1, []))
            _, wrong = visit(play, "lab-v1")
            self.assertRegex(wrong[0], "met every patient")
            with self.assertRaises(ValueError):
                play.play("careful", fd=0, output=None)
            with self.assertRaisesRegex(ValueError, "has the policies stop"):
                list(play.compare(["follow"]))

            (row,) = play.ranking()
            self.assertEqual((row["met"], row["lost"], row["score"]), (3, 1, 0.0))
            path = play.open()
            body = json.loads(path.read_text())
            self.assertEqual(exam.check(body), 3)
            self.assertEqual(exam.check(body, folder), 3)
            for name, change in (
                ("another key", lambda b: b.update(key="0" * 64)),
                ("another seal", lambda b: b.update(seal="0" * 64)),
                ("a better end", lambda b: b["episodes"][0].update(success=True)),
                ("a forgotten patient", lambda b: b["lost"].clear()),
                ("another patient", lambda b: b["cases"]["x01"].update(rise_mm=0.0)),
            ):
                with self.subTest(name), self.assertRaises(ValueError):
                    bad = deepcopy(body)
                    change(bad)
                    exam.check(bad)

            # The page has the round as a set of its own, with its recordings.
            page = Evaluation(folder, {}, folder)
            self.assertEqual(page.sets(), ["exam"])
            board = page.board("exam")
            self.assertEqual(board["standings"], body["standings"])
            first = body["episodes"][0]
            self.assertTrue(board["episodes"][0]["here"])
            self.assertEqual(page.episode(first["case"], "lab-v1")["policy"], "lab-v1")

            # Anyone with the simulator gets the same end from the same commands.
            path = folder / f"{first['case']}-lab-v1.json"
            record = json.loads(path.read_text())
            hidden = json.loads(json.dumps(asdict(play.cases[first["case"]])))
            self.assertEqual(record["hidden"], hidden)
            again(record, view=lambda env: lambda: None)

    def test_the_command_lets_a_policy_in_once(self):
        with TemporaryDirectory() as tmp:
            folder = str(Path(tmp) / "round")
            studio = sys.executable, "-m", "drillbench.studio.cli", "exam"
            run = partial(subprocess.run, check=True, capture_output=True, text=True)
            said = run([*studio, "new", folder, "--task", TASK, "--patients", "2"])
            self.assertNotIn(exam.Round(folder).key, said.stdout + said.stderr)
            enter = [*studio, "run", folder, "--agent", "lab-v1"]
            end = client.connect(enter, lambda hello: lambda obs: dict(report=HANDOVER))
            self.assertEqual((end["type"], end["episodes"]), ("complete", 2))
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                client.connect(enter, None)
            self.assertIn("|1|`lab-v1`|0.00|", run([*studio, "rank", folder]).stdout)

    def test_a_public_word_changes_the_patients_and_comes_once(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "round"
            exam.new(folder, two.TASK, 4, "tomorrow's first lottery number")
            play = exam.Round(folder)
            with self.assertRaisesRegex(ValueError, "tomorrow's first"):
                play.play("lab-v1", fd=0, output=None)
            play.mix("31")
            play = exam.Round(folder)
            self.assertNotEqual(play.cases, dict(exam.patients(two.TASK, 4, play.key)))
            with self.assertRaisesRegex(ValueError, "does not wait"):
                play.mix("32")
            body = json.loads(play.open().read_text())
            self.assertEqual(exam.check(body), 0)
            for change in dict(word="32"), dict(word_from="yesterday's number"):
                with self.subTest(change), self.assertRaises(ValueError):
                    exam.check(dict(body, **change))
            exam.new(Path(tmp) / "plain", two.TASK, 4)
            with self.assertRaisesRegex(ValueError, "does not wait"):
                exam.Round(Path(tmp) / "plain").mix("31")

    def test_a_changed_simulator_ends_the_round(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "round"
            notice = exam.new(folder, TASK, 2)
            notice["profile"]["code"] = "0" * 64
            (folder / "notice.json").write_text(json.dumps(notice))
            with self.assertRaisesRegex(ValueError, "simulator has changed"):
                exam.Round(folder).play("lab-v1", fd=0, output=None)
            (folder / "key.txt").write_text("0" * 64)
            with self.assertRaisesRegex(ValueError, "not the one that was sealed"):
                exam.Round(folder)


class Announced(unittest.TestCase):
    """The rounds that this repository tells of."""

    def test_a_round_is_sealed_before_it_starts_and_whole_once_it_is_open(self):
        folder = Path(__file__).parents[1] / "benchmarks"
        rounds = sorted(folder.glob("round-*.json"))
        self.assertTrue(rounds)
        for path in rounds:
            body = json.loads(path.read_text())
            with self.subTest(path.name):
                self.assertEqual(body["format"], exam.FORMAT)
                self.assertRegex(body["seal"], "^[0-9a-f]{64}$")
                if "key" in body:
                    self.assertGreaterEqual(exam.check(body), body["patients"])
                    continue
                said = "format task patients word_from word seal drawn profile"
                self.assertEqual(set(body), set(said.split()))
                self.assertTrue(body["word_from"] and not body["word"])


if __name__ == "__main__":
    unittest.main()
