"""Run exactly the commands a participant sees. Files are the public API."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from drillbench.studio.catalog import Catalog
from drillbench.studio.cli import main
from drillbench.studio.competition import entry_spec
from drillbench.studio.rig import Rig
from drillbench.studio.sdk import write_tape


class Participant(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def invoke(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(list(map(str, argv))), 0)
        return output.getvalue()

    def test_challenge_and_persisted_rank_are_recomputable(self):
        sub, report = self.root / "sub.json", self.root / "eval.json"
        self.invoke("challenge", "--agent", "lab 2", "--out", sub)
        entry_spec(json.loads(sub.read_text()))
        workspace = self.root / "work"
        result = self.invoke("score", sub, "--workspace", workspace, "--out", report)
        self.assertIn("lab 2", result)
        doc = json.loads(report.read_text())
        self.assertEqual(doc["study"]["total"], 4)
        self.assertEqual(len(doc["leaders"]), 6)
        rank = self.invoke("leaders", "--workspace", workspace)
        self.assertIn("lab 2", rank)
        self.assertEqual(len(Catalog(workspace / "studio.sqlite").studies()), 1)
        self.invoke("score", sub, "--workspace", workspace)
        self.assertEqual(len(Catalog(workspace / "studio.sqlite").studies()), 1)

    def test_read_csv_replay_and_no_overwrite(self):
        path = self.root / "project.json"
        command = self.root / "actions.csv"
        command.write_text(write_tape(["hold"] * 105))
        self.invoke("run", "--commands", command, "--lag-ms", "100", "--out", path)
        doc = json.loads(path.read_text())
        self.assertEqual(doc["project"]["lag"], 1)
        self.assertEqual(doc["project"]["tape"], ["hold"] * 105)
        before = path.read_bytes()
        with self.assertRaises(SystemExit):
            main(["run", "--out", str(path)])
        self.assertEqual(path.read_bytes(), before)
        actual = self.root / "report.json"
        self.invoke("replay", path, "--out", actual)
        self.assertEqual(json.loads(actual.read_text())["scores"][0]["cut"], 0)
        doc["project"]["paths"][0]["digest"] = "bad"
        path.write_text(json.dumps(doc))
        with self.assertRaises(SystemExit):
            main(["replay", str(path), "--out", str(self.root / "reject.json")])
        self.assertFalse((self.root / "reject.json").exists())

    def test_backup_and_restore_into_new_folder(self):
        store = Catalog(self.root / "work/studio.sqlite")
        store.submit(
            "demo",
            dict(cases=["005"], policies=["rig_intact"], lags=[0], rigs=[Rig().data()]),
        )
        self.invoke(
            "backup", "--workspace", store.path.parent, "--out", self.root / "backup"
        )
        self.invoke(
            "restore", self.root / "backup", "--workspace", self.root / "restored"
        )
        copy = Catalog(self.root / "restored/studio.sqlite")
        self.assertEqual(copy.studies()[0]["state"], "paused")
        self.assertEqual(store.studies()[0]["state"], "queued")
        with self.assertRaises(SystemExit):
            main(
                [
                    "restore",
                    str(self.root / "backup"),
                    "--workspace",
                    str(store.path.parent),
                ]
            )

    def test_rerun_recomputes_a_new_project_without_authenticating_the_source(self):
        from drillbench.studio.core import Runtime

        engine = Runtime()
        project = engine.record("005", 1, Rig(), ["hold"] * 105)
        project = engine.fork(project, 0, 17, 3, "lift")
        expected = dict(project=project, index=1, compare=0, tick=19)
        source = self.root / "other.json"
        fresh = self.root / "fresh.json"
        foreign = json.loads(json.dumps(expected))
        for path in foreign["project"]["paths"]:
            path["digest"] = "a" * 64
        source.write_text(json.dumps(foreign))
        before = source.read_bytes()
        with self.assertRaises(SystemExit):
            main(["replay", str(source)])
        message = self.invoke("rerun", source, "--out", fresh)
        self.assertIn("2/2 path digests changed", message)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(json.loads(fresh.read_bytes()), expected)
        self.invoke("replay", fresh)
        with self.assertRaises(SystemExit):
            main(["rerun", str(source), "--out", str(source)])
        self.assertEqual(source.read_bytes(), before)
        with self.assertRaises(SystemExit):
            main(["replay", str(source)])

    def test_rerun_rejects_malformed_paths_and_inconsistent_inputs(self):
        from copy import deepcopy
        from drillbench.studio.core import Runtime

        engine = Runtime()
        project = engine.open("005", "rig_goal")
        for key, value in (
            ("paths", [dict(digest="invalid")]),
            ("paths", [dict(digest=5)]),
            ("asset", "a" * 64),
            ("setup", "f" * 64),
            ("engine", "unknown"),
            ("lag", 1),
        ):
            corrupted = deepcopy(project)
            corrupted[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                engine.rerun(corrupted)

    def test_paired_heat_control_project_is_portable(self):
        original = self.root / "heat.json"
        pair = self.root / "pair.json"
        report = self.root / "report.json"
        self.invoke("run", "--policy", "rig_heat", "--out", original)
        self.invoke("control", original, "--tick", "87", "--out", pair)
        doc = json.loads(pair.read_text())
        self.assertEqual((doc["index"], doc["compare"], doc["tick"]), (0, 1, 87))
        self.invoke("replay", pair, "--out", report)
        first, control = json.loads(report.read_text())["scores"]
        self.assertEqual(first["cut"], control["cut"])
        self.assertLess(first["leak"], control["leak"])

    def test_bad_submission_does_not_touch_store(self):
        path = self.root / "bad.json"
        path.write_text('{"agent":"a", "agent":"b"}')
        with self.assertRaises(SystemExit):
            main(["score", str(path), "--workspace", str(self.root / "work")])
        self.assertFalse((self.root / "work").exists())
