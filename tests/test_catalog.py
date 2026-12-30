"""Durable research projects and interrupted evaluations."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from drillbench.studio.catalog import Catalog, Conflict, clean_document
from drillbench.studio.core import Runtime, score
from drillbench.studio.jobs import execute, validate_spec, groups, Worker
from drillbench.studio.rig import Rig


class Studies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Runtime()
        project = cls.engine.open("005", "rig_goal", 0)
        cls.doc = dict(project=project, index=0, compare=0, tick=20)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db.sqlite"
        self.store = Catalog(self.path)
        self.spec = dict(
            cases=["005", "113"], policies=["rig_goal"], lags=[0], rigs=[Rig().data()]
        )

    def test_immutable_history_new_revision(self):
        store = self.store
        a = store.save("  조건 A  ", "first", self.doc)
        self.assertEqual(a["title"], "조건 A")
        self.assertEqual(a["revision"], 1)
        k = a["id"]
        b = store.save("조건 B", "", dict(self.doc, tick=50), k, 1)
        self.assertEqual(b["revision"], 2)
        self.assertEqual(store.project(k, 1)["document"]["tick"], 20)
        self.assertEqual(Catalog(self.path).project(k)["document"]["tick"], 50)
        self.assertEqual([r["revision"] for r in store.history(k)], [2, 1])
        with self.assertRaises(Conflict):
            store.save("stale", "", self.doc, k, 1)
        self.assertEqual(store.projects(False)[0]["title"], "조건 B")
        store.archive(k, 2, True)
        self.assertEqual(store.projects(False), [])
        with self.assertRaises(Conflict):
            store.save("overwrite", "", self.doc, k, 2)
        archived = store.projects(True)[0]
        store.archive(k, archived["revision"], False)
        self.assertEqual(store.project(k)["document"], dict(self.doc, tick=50))

    def test_restore_backup_and_strict_input(self):
        a = self.store.save("test", "", self.doc)
        path = self.path.with_name("backup.sqlite")
        self.store.backup(path)
        self.assertEqual(Catalog(path).project(a["id"])["document"], self.doc)
        with self.assertRaises((ValueError, FileExistsError)):
            self.store.backup(path)
        for name in ("", "  ", "abc\nfoo", "x" * 121, "\u202eevil"):
            with self.assertRaises(ValueError):
                self.store.save(name, "", self.doc)
        for patch in (
            {"tick": True},
            {"compare": 1},
            {"index": -1},
            {"url": "x"},
            {"project": {}},
        ):
            with self.assertRaises(ValueError):
                clean_document({**self.doc, **patch})
        with self.store.connection() as db:
            db.execute("UPDATE revisions SET document = '{}'")
        with self.assertRaises(ValueError):
            self.store.project(a["id"])

    def test_spec_and_malformed_jobs(self):
        for patch in (
            {"cases": []},
            {"cases": ["000"]},
            {"lags": [True]},
            {"policies": ["bad"]},
            {"lags": [0, 0]},
            {"cases": ["005", "005"]},
            {"rigs": [{}, {}]},
            {"p": 1},
            {"rigs": [Rig().data()] * 3},
        ):
            with self.assertRaises(ValueError):
                validate_spec({**self.spec, **patch})
        self.assertEqual(validate_spec(self.spec), self.spec)

    def test_queue_cancel_restart_and_exact_resume(self):
        s = self.store
        job = s.submit("pilot", self.spec)
        k = job["id"]
        self.assertEqual(job["total"], 2)
        first = s.claim()
        self.assertEqual(first["slot"], 0)
        s.finish(first, execute(self.engine, first))
        self.assertEqual(s.study(k)["done"], 1)
        second = s.claim()
        self.assertEqual(second["slot"], 1)
        s.transition(k, "cancel")
        self.assertIsNone(s.claim())
        self.assertFalse(s.finish(second, {"invalid": True}))
        self.assertEqual(s.study(k)["state"], "cancelled")
        s.transition(k, "resume")
        self.assertEqual(s.claim()["slot"], 1)
        self.assertEqual(s.recover(), 1)
        self.assertEqual(s.study(k)["state"], "paused")
        s.transition(k, "resume")
        again = s.claim()
        result = execute(self.engine, again)
        self.assertTrue(s.finish(again, result))
        self.assertIsNone(s.claim())
        detail = s.study(k)
        self.assertEqual(detail["state"], "done")
        self.assertEqual(detail["done"], 2)
        self.assertEqual(
            detail["results"][0]["score"],
            score(self.engine.trace(self.doc["project"], 0)),
        )
        summary = groups(detail)
        self.assertEqual({a["split"] for a in summary}, {"development", "evaluation"})
        self.assertEqual(sum(a["complete"] for a in summary), 2)
        self.assertEqual(sum(a["unique_cases"] for a in summary), 2)
        with self.assertRaises(Conflict):
            s.transition(k, "resume")

    def test_blocked_trials_are_not_dropped_from_summary(self):
        spec = deepcopy(self.spec)
        spec.update(cases=["005"], rigs=[Rig(base_y=-400).data(), Rig().data()])
        k = self.store.submit("unreachable", spec)["id"]
        for _ in range(2):
            task = self.store.claim()
            self.store.finish(task, execute(self.engine, task))
        detail = self.store.study(k)
        self.assertEqual(detail["errors"], 1)
        summary = groups(detail)
        self.assertEqual(sum(a["total"] for a in summary), 2)
        self.assertEqual(sum(a["complete"] for a in summary), 1)
        self.assertEqual(sum(a["errors"] for a in summary), 1)
        self.assertEqual(detail["results"][0]["error"], "unreachable")

    def test_background_process_stops(self):
        import time

        s = self.store
        k = s.submit("bg", {**self.spec, "cases": ["005"]})["id"]
        worker = Worker(s)
        try:
            worker.start()
            until = time.monotonic() + 30
            while time.monotonic() < until and s.study(k)["state"] != "done":
                time.sleep(0.05)
            self.assertEqual(s.study(k)["done"], 1)
        finally:
            worker.close()
        self.assertFalse(worker.alive)
