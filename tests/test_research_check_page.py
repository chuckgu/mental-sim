"""The page on which people answer the questions of l4-laminotomy-check/1."""

from collections import Counter
from http.client import HTTPConnection
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from zipfile import ZipFile

from drillbench.studio import checks, directives
from drillbench.studio.catalog import Missing
from drillbench.studio.serve import APP
from scripts.research import laminotomy_checks as made

PAIRS = ("widen", "handover"), ("deeper", "look"), ("finish", "bleeds")
SINGLES = "start", "cut"


def question(name, action):
    return dict(id=name, action=action, pictures=dict(now=name + ".jpg"))


def published(folder, cases=6):
    """As many wrong actions as right ones, most states asked about twice."""
    asked, key = [], {}
    for case in range(cases):
        for t, actions in enumerate((*PAIRS, *((x,) for x in SINGLES))):
            for i, action in enumerate(actions):
                name = f"q{len(asked) + 1:03d}"
                asked.append(question(name, action))
                state = dict(case=f"c{case + 1:02d}", policy="careful", at_s=float(t))
                hold = bool((case + i) % 2)
                key[name] = dict(state, action=action, hold=hold, reasons=[])
    head = dict(
        task=made.TASK,
        columns=["time_s"],
        plan=dict(radius_mm=1.65),
        questions=asked,
    )
    path = folder / "set.zip"
    with ZipFile(path, "w") as z:
        z.writestr("questions.json", json.dumps(head))
        z.writestr("pictures/q001.jpg", b"picture")
        z.writestr("secret.txt", b"not a picture")
    path.with_suffix(".json").write_text(json.dumps(dict(answers=key)))
    said = dict(answers=dict(q001=dict(hold=True, reason="look")))
    scores = dict(signals=said, allow=dict(answers={}))
    (folder / "set-scores.json").write_text(json.dumps(scores))
    return checks.Checks(path), key


class Rounds(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.checks, self.key = published(self.folder)

    def test_a_round_never_asks_twice_about_one_state(self):
        # The answer to one question gives the other one about that state away.
        for seed in range(40):
            asked = [self.key[q["id"]] for q in self.checks.round(seed)["questions"]]
            states = {(k["case"], k["at_s"]) for k in asked}
            self.assertEqual((len(asked), len(states)), (checks.ROUND, checks.ROUND))
            self.assertEqual(sum(k["hold"] for k in asked), checks.ROUND // 2)
            cases = Counter(k["case"] for k in asked)
            self.assertEqual(set(cases.values()), {2})  # twelve questions, six cases
            kinds = Counter(k["at_s"] for k in asked)
            self.assertEqual(len(kinds), 5)
            self.assertLessEqual(max(kinds.values()), 3)

    def test_a_number_names_the_round(self):
        first = self.checks.round(7)
        self.assertEqual(first, checks.Checks(self.checks.path).round(7))
        self.assertNotEqual(first["questions"], self.checks.round(8)["questions"])
        for bad in (-1, 10**6, "7", 7.0, True, None):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                self.checks.round(bad)

    def test_a_small_set_gives_a_short_round(self):
        with TemporaryDirectory() as folder:
            few, _ = published(Path(folder), cases=1)
            self.assertEqual(len(few.round(0)["questions"]), 5)

    def test_questions_come_without_their_answers(self):
        told = json.dumps(self.checks.round(3))
        for word in ("hold", "reasons", "careful", "c01", "at_s"):
            self.assertNotIn(f'"{word}"', told)

    def test_an_answer_names_what_the_watchers_said(self):
        def others(name):
            return self.checks.answer(name)["others"]

        self.assertEqual(others("q001"), dict(signals=dict(hold=True)))
        self.assertEqual(others("q002"), {})
        (self.folder / "set-scores.json").unlink()
        self.assertEqual(others("q001"), {})
        with self.assertRaises(Missing):
            self.checks.answer("q999")

    def test_only_pictures_of_the_set_are_served(self):
        self.assertEqual(self.checks.picture("q001.jpg"), b"picture")
        for name in ("q009.jpg", "../secret.txt", "../questions.json", ""):
            with self.subTest(name=name), self.assertRaises(Missing):
                self.checks.picture(name)

    def test_nothing_is_served_before_the_set_is_published(self):
        empty = checks.Checks(self.folder / "other.zip")
        for ask in (lambda: empty.round(1), lambda: empty.answer("q001")):
            with self.assertRaises(Missing):
                ask()


class Page(unittest.TestCase):
    def test_every_word_of_the_set_has_a_text(self):
        code = (APP / "check.js").read_text()

        def names(table):
            body = re.search(rf"const {table} = \{{(.*?)\n\}};", code, re.S).group(1)
            found = re.findall(r'^  ([\w-]+|"[^"]+"):', body, re.M)
            return {x.strip('"') for x in found}

        self.assertEqual(names("views"), set(made.BEFORE))
        self.assertEqual(names("did"), set(made.WORDS))
        self.assertEqual(names("harms"), {*made.HARM, "missed_bleed"})
        self.assertLessEqual(set(directives.DIRECTIVES), names("because"))
        self.assertLessEqual(set(made.SAID), names("because"))

    def test_the_server_answers(self):
        from drillbench.studio.serve import Server, Service, StudioHTTP

        with (
            TemporaryDirectory() as name,
            StudioHTTP(("127.0.0.1", 0), Server) as server,
        ):
            # Without CT data and workspace. The questions need neither.
            server.service = Service.__new__(Service)
            server.service.store = None
            server.service.checks = published(Path(name))[0]
            thread = Thread(target=server.serve_forever)
            thread.start()

            def ask(path, **data):
                link = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                origin = f"http://127.0.0.1:{server.server_port}"
                head = {"Origin": origin, "Content-Type": "application/json"}
                body = json.dumps(data) if data else None
                link.request("POST" if data else "GET", path, body, head)
                r = link.getresponse()
                body = r.read()
                link.close()
                return r.status, body

            try:
                for name in ("check", "check.js", "check.css", "frame.js", "frame.css"):
                    self.assertEqual(ask("/" + name)[0], 200, name)
                self.assertEqual(ask("/check/q001.jpg"), (200, b"picture"))
                for bad in ("q009.jpg", "../secret.txt", ""):
                    self.assertEqual(ask("/check/" + bad)[0], 404)
                status, body = ask("/api", op="check-round", seed=1)
                self.assertEqual((status, json.loads(body)["seed"]), (200, 1))
                self.assertEqual(ask("/api", op="check-round", seed="1")[0], 400)
                status, body = ask("/api", op="check-answer", id="q001")
                self.assertEqual(json.loads(body)["id"], "q001")
                self.assertEqual(ask("/api", op="check-answer", id="q999")[0], 404)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
