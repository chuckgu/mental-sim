"""Product contracts tested against the same CT and physics as the UI."""

from copy import deepcopy
import json
import unittest

from drillbench.studio.core import Runtime, score


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Runtime()
        cls.base = cls.engine.open("005", "exchange", 0)

    def test_strict_project_and_boundaries(self):
        e, p = self.engine, self.base
        for key, bad in [
            ("lag", True),
            ("engine", "stale"),
            ("case", "111"),
            ("asset", "other"),
            ("policy", "unknown"),
            ("extra", "value"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                e.validate({**p, key: bad})
        for edit in [
            (0, 105, 1, "hold"),
            (1, 0, 1, "lift"),
            (0, -1, 2, "hold"),
            (0, 10, 0, "hold"),
            (0, 100, 6, "hold"),
            (0, 0, 1, "oops"),
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                e.fork(p, *edit)
        with self.assertRaises(ValueError):
            e.seek(p, -1, 0)
        self.assertEqual(e.seek(p, 0, 0).k, 0)
        q = e.fork(p, 0, 104, 1, "rinse")
        self.assertEqual(e.trace(q, 1)[-1]["command"], "rinse")
        self.assertEqual(len(p["paths"]), 1)
        q["paths"][1]["parent"] = 1
        with self.assertRaises(ValueError):
            e.validate(q)

    def test_fork_replay(self):
        e, p = self.engine, self.base
        q = e.fork(p, 0, 30, 12, "lift")
        a, b = e.trace(q, 0), e.trace(q, 1)
        self.assertEqual(a[:31], b[:31])
        self.assertGreater(a[42]["cut"], b[42]["cut"])
        self.assertEqual(a[43]["request"], b[43]["request"])
        self.assertNotEqual(score(a)["complete"], score(b)["complete"])
        r = e.fork(q, 1, 42, 2, "rinse")
        self.assertEqual(e.trace(r, 2)[:43], b[:43])
        saved = json.loads(json.dumps(r))
        original = deepcopy(saved)
        fresh = Runtime()
        fresh.validate(saved)
        self.assertEqual(fresh.trace(saved, 1), b)
        for idx, k in [(0, 37), (1, 37), (0, 28), (0, 42), (1, 105)]:
            state = fresh.seek(saved, idx, k)
            self.assertEqual(state.record()["cut"], [a, b][idx][k]["cut"])
        self.assertEqual(saved, original)
        saved["paths"][1]["action"] = "left"
        with self.assertRaises(ValueError):
            e.validate(saved)

    def test_pending_action(self):
        e = self.engine
        p = e.open("111", "fine_stop", 1)
        q = e.fork(p, 0, 0, 2, "lift")
        a, b = e.trace(q, 0), e.trace(q, 1)
        self.assertEqual(b[1]["request"], "lift")
        self.assertEqual(a[1]["command"], b[1]["command"])
        self.assertEqual(a[1]["z"], b[1]["z"])
        self.assertEqual(b[2]["command"], "lift")
        self.assertNotEqual(a[2]["z"], b[2]["z"])

    def test_headless_report(self):
        from drillbench.studio.bench import report

        e, p = self.engine, self.base
        q = e.fork(p, 0, 30, 10, "lift")
        doc = report(e, q, 1, 0, 40)
        self.assertEqual(doc["project"], q)
        self.assertEqual(len(doc["traces"]), 2)
        self.assertEqual(doc["traces"][1][40]["cut"], e.seek(q, 1, 40).record()["cut"])
        self.assertEqual(doc["scores"][0], score(e.trace(p, 0)))
        self.assertAlmostEqual(doc["scores"][0]["cut"], 101.4074074074)
        self.assertAlmostEqual(doc["scores"][1]["cut"], 73.2222222222)
        self.assertEqual(doc["scores"][1]["blocked"], 4)
        with self.assertRaises(ValueError):
            report(e, q, 1, 2, 40)

    def test_callers_cannot_modify_cached_results_or_parent(self):
        e = Runtime()
        p = e.open()
        q = e.fork(p, 0, 30, 10, "lift")
        digest = p["paths"][0]["digest"]
        e.trace(p, 0)[30]["cut"] = -1
        self.assertEqual(e.open()["paths"][0]["digest"], digest)
        e.validate(p)[0][30]["cut"] = -2
        self.assertAlmostEqual(e.trace(p, 0)[30]["cut"], 72.85185185185)
        q["paths"][0]["digest"] = ""
        self.assertEqual(p["paths"][0]["digest"], digest)

    def test_fit_samples_remaining_bone_only_in_the_cut_volume(self):
        import numpy as np
        from drillbench.spine.anatomy import LO
        from scripts.check_studio_fit import occupied

        state = self.engine.seek(self.base, 0, 0)
        points = np.array([[-5.0, -8.0, 30.0], [-5.0, -8.0, 39.0], LO - 200])
        self.assertEqual(occupied(state, points).tolist(), [True, False, False])
        state = self.engine.seek(self.base, 0, 105)
        self.assertEqual(occupied(state, points).tolist(), [False, False, False])
