"""Shared record and ranking tests. A task may have no renderer or accelerator."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from drillbench.exam import records, rounds


@dataclass(frozen=True)
class Case:
    goal: int


def patients(n, key):
    for index in range(n):
        yield f"e{index}", Case(goal=index + len(key))


def judge(summary, trace):
    return dict(success=trace[-1] == summary["goal"], harm=False, directives={})


def episode(record):
    score = records.judged(record, judge)
    return dict(
        case=record["case"],
        policy=record["policy"],
        time_s=score["time_s"],
        success=score["success"],
        harm=score["harm"],
        directives=score["directives"],
        steps=records.steps(record["trace"], record["seen"]),
    )


NAME = "count/1"


def profile():
    return {"task": NAME, "code": "fixture"}


class Count(rounds.Round):
    default_task = NAME
    default_count = 2
    tasks = {
        NAME: rounds.Task(
            format="count-exam/1",
            maximum=4,
            plan={"increment": 1},
            kind="count",
            profile=profile,
            patients=patients,
            episode=episode,
            summarise=lambda rows, cases: {r["policy"]: {} for r in rows},
        )
    }


class Exercise(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "test"
        self.notice = Count.new(self.folder)
        self.play = Count(self.folder)

    def write(self, label, names, seen):
        case = self.play.cases[label]
        body = dict(
            trace=[0, case.goal],
            seen=seen,
            summary=dict(time_s=1.5, goal=case.goal, task=NAME),
        )
        body["summary"].update(judge(body["summary"], body["trace"]))
        records.group(self.folder, label, case, profile(), {p: body for p in names})

    def test_shared_prefix_without_an_image_and_task_owned_observations(self):
        seen = dict(pressure=[[2.1], [2.3]], marker=[[1, 3, 2], None])
        self.write("e0", ["right", "left"], seen)
        self.write("e1", ["left", "right"], {})
        self.assertFalse(list(self.folder.glob("*.zip")))
        entry = records.read(self.folder, "e0", "left", profile())
        self.assertEqual(entry["seen"], seen)
        self.assertIsNone(entry["film"])
        self.assertEqual(entry["shared"], ["left", "right"])
        self.assertEqual(
            records.read(self.folder, "e0", "right", profile())["checksum"],
            entry["checksum"],
        )
        rows, origin = records.collect(
            self.folder, self.play.cases, ["left", "right"], episode
        )
        self.assertEqual([x["policy"] for x in rows], ["left", "right"] * 2)
        self.assertEqual(origin, {"profile": profile()})
        table = self.play.open()
        self.assertEqual(table.name, "round.count.json")
        self.assertEqual(Count.check(json.loads(table.read_text()), self.folder), 4)
        entry["seen"]["marker"][0][1] = 0
        with self.assertRaisesRegex(ValueError, "changed"):
            episode(entry)

    def test_mark_on_first_answer_resume_and_abandoned_patient(self):
        first, second = self.play.remaining("agent")
        self.assertEqual(Count(self.folder).remaining("agent"), [first, second])
        self.play.consume(first, "agent")
        with self.assertRaises(FileExistsError):
            self.play.consume(first, "agent")
        self.assertEqual(Count(self.folder).remaining("agent"), [second])
        self.play.consume(second, "agent")
        self.write(second, ["agent"], [1, 2])
        with self.assertRaisesRegex(ValueError, "every patient"):
            self.play.remaining("agent")
        body = json.loads(self.play.open().read_text())
        self.assertEqual(body["lost"], {"agent": [first]})
        self.assertEqual(body["standings"][0]["score"], 0.5)
        self.assertEqual(Count.check(body, self.folder), 2)
        body["lost"]["agent"].append(second)
        with self.assertRaisesRegex(ValueError, "twice"):
            Count.check(body)

    def test_task_boundaries_and_record_identity(self):
        self.write("e0", ["one"], [])
        path = self.folder / "e0-one.json"
        value = json.loads(path.read_text())
        for key, other in (
            ("policy", "two"),
            ("case", "e1"),
            ("profile", dict(profile(), task="another/1")),
        ):
            path.write_text(json.dumps(dict(value, **{key: other})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                records.read(self.folder, "e0", "one", profile())
            if key in ("case", "policy"):
                with self.subTest(moved=key), self.assertRaises(ValueError):
                    records.collect(self.folder, ["e0"], ["one"], episode)
        value["profile"] = dict(profile(), task="another/1")
        with self.assertRaisesRegex(ValueError, "task"):
            episode(value)
        with self.assertRaises(ValueError):
            Count.new(self.folder.parent / "other", "other/1")
        with self.assertRaises(ValueError):
            Count.new(self.folder.parent / "large", n=5)

    def test_shared_labels_cannot_mix_tasks_and_summaries_can_group_by_patient(self):
        other = "count/2"

        def by_size(rows, cases):
            return {row["policy"]: {"goal": cases[row["case"]]["goal"]} for row in rows}

        class Both(Count):
            tasks = {
                **Count.tasks,
                other: replace(
                    Count.tasks[NAME],
                    profile=lambda: dict(profile(), task=other),
                    patients=lambda n, key: (("e0", Case(11)), ("e1", Case(12))),
                    summarise=by_size,
                ),
            }

        folder = self.folder.parent / "second"
        notice = Both.new(folder, other)
        play = Both(folder)
        self.assertNotEqual(play.cases["e0"], self.play.cases["e0"])
        self.write("e0", ["one"], [])
        file = "e0-one.json"
        (folder / file).write_bytes((self.folder / file).read_bytes())
        with self.assertRaises(ValueError):
            play.open()
        data = dict(
            summary=dict(time_s=2, task=other, goal=11),
            trace=[11],
            seen={"m": [[1, 2]]},
        )
        data["summary"].update(judge(data["summary"], data["trace"]))
        records.group(folder, "e0", play.cases["e0"], notice["profile"], {"one": data})
        out = json.loads(play.open().read_text())
        self.assertEqual(out["policies"], {"one": {"goal": 11}})
        self.assertEqual(Both.check(out, folder), 1)
        with self.assertRaisesRegex(ValueError, "task"):
            Both.check(dict(out, profile=profile()))

    def test_optional_replay_bytes_do_not_enter_the_episode_checksum(self):
        case = self.play.cases["e0"]
        body = dict(summary={"task": NAME}, seen={"indices": [3]}, trace=[])
        for name, film in [("snap", b"compressed state"), ("plain", None)]:
            records.record(self.folder, "e0", case, name, profile(), body, [name], film)
        data = records.read(self.folder, "e0", "snap", profile())
        self.assertEqual(data["film"], sha256(b"compressed state").hexdigest())
        self.assertEqual(
            (self.folder / "e0-snap.film").read_bytes(), b"compressed state"
        )
        plain = records.read(self.folder, "e0", "plain", profile())
        self.assertEqual(data["checksum"], plain["checksum"])
        self.assertFalse((self.folder / "e0-plain.film").exists())

    def test_a_compiled_source_counts_only_when_its_caller_is_reachable(self):
        src = self.folder / "native"
        src.mkdir()
        (src / "tissue.py").write_text("def cut(): return library('piece')\n")
        (src / "piece.cpp").write_text("int dimension = 2;\n")
        (src / "other.py").write_text("k = 2\n")
        before = records.code("tissue", root=src), records.code("other", root=src)
        (src / "piece.cpp").write_text("int dimension = 3;\n")
        self.assertNotEqual(before[0], records.code("tissue", root=src))
        self.assertEqual(before[1], records.code("other", root=src))

    def test_code_follows_only_the_selected_implementation(self):
        src = self.folder / "src"
        src.mkdir()
        (src / "a.py").write_text("def run():\n    from common import direct\n")
        (src / "b.py").write_text("import common\n")
        (src / "common.py").write_text("direct = 1\n")
        old = [records.code(entry, root=src) for entry in ("a", "b")]
        (src / "a.py").write_text("from common import direct\n")
        self.assertEqual(records.code("b", root=src), old[1])
        self.assertNotEqual(records.code("a", root=src), old[0])
        (src / "common.py").write_text("direct = 2\n")
        self.assertNotEqual(records.code("b", root=src), old[1])

    def test_shared_code_runs_without_third_party_packages(self):
        subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "from drillbench.exam import records, rounds; "
                "assert rounds.luck([1, 1], [0, 0]) == 0.5; "
                "assert len(records.steps([], {'x':[1]})) == 16",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
