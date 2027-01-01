"""The first page: what is listed, the body, and where every address leads."""

from http.client import HTTPConnection
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import numpy as np

from drillbench.benches import BENCHES
from drillbench.studio.evaluation import Evaluation, SETS
from drillbench.studio.flavectomy import TASK as LIGAMENT
from drillbench.studio.home_scores import latest, overview
from drillbench.studio.laminotomies import TASKS
from drillbench.studio.serve import HOME, STATIC, Server, Service, StudioHTTP

ROOT = Path(__file__).parents[1]
BODY = ROOT / "assets/body/body.bin"


def body():
    raw = BODY.read_bytes()
    size = struct.unpack("<I", raw[:4])[0]
    head = json.loads(raw[4 : 4 + size])
    parts = {
        name: {
            k: np.frombuffer(raw, a["type"], a["n"], 4 + size + a["at"])
            for k, a in arrays.items()
        }
        for name, arrays in head["parts"].items()
    }
    return head, parts


class List(unittest.TestCase):
    def test_every_bench_can_be_shown_and_every_open_task_can_be_run(self):
        regions = body()[0]["regions"]
        page = (HOME / "body.js").read_text()
        known = {task.split("/")[0] for task in (*TASKS, LIGAMENT)}
        self.assertEqual(len({b.id for b in BENCHES}), len(BENCHES))
        for b in BENCHES:
            with self.subTest(b.id):
                self.assertIn(b.region, regions)
                self.assertRegex(page, rf"(?m)^  {b.region}: {{ yaw: ")
                self.assertTrue(all(b.name) and all(b.place))
                self.assertTrue(b.url is None or b.url in STATIC)
                for t in b.tasks:
                    self.assertTrue(all(t.name) and all(t.about))
                    self.assertEqual(t.open, t.id in known, t.id)
                    where, _, query = (t.url or "").partition("?set=")
                    self.assertEqual(where, "/evaluation" if t.open else "")
                    self.assertTrue(not query or query in SETS)
                # A bench can be looked at before a robot can be tested on it.
                self.assertTrue(b.url or not any(t.open for t in b.tasks))

    def test_robot_policies_are_bound_to_the_edition_before_the_results_arrive(self):
        data = overview(SETS)
        robots = data["robots"]
        self.assertEqual(len({r["id"] for r in robots}), len(robots))
        for robot in robots:
            self.assertTrue(all(robot["name"]))
        policies = {r["id"]: r["policies"] for r in robots}
        for name, lamina, ligament in (
            ("instructions", "follow", "touch"),
            ("plan", "force", "plan"),
        ):
            self.assertEqual(policies[name]["l4-laminotomy/4"], lamina)
            self.assertEqual(policies[name]["l4-flavectomy/2"], ligament)

    def test_a_released_table_suffices_and_a_notice_or_local_trial_never_displaces_it(
        self,
    ):
        with TemporaryDirectory() as name:
            folder = Path(name) / "benchmarks"
            folder.mkdir()
            exam = ROOT / "benchmarks/round-1.json"
            published = {"exam-4": exam, "flavectomy-exam-2": None}
            first = latest(published)
            self.assertEqual(list(first), ["l4-laminotomy"])
            result = first["l4-laminotomy"]
            self.assertEqual(result["set"], "exam-4")
            sealed = [
                {k: r[k] for k in r if k != "corrected"} for r in result["standings"]
            ]
            self.assertEqual(sealed, json.loads(exam.read_text())["standings"])
            self.assertEqual(
                set(result), {"task", "set", "standings", "drawn", "patients"}
            )

            opened = dict(
                task="l4-flavectomy/2",
                drawn="2027-01-02",
                patients=48,
                standings=[dict(agent="touch", harm=3)],
                key="test",
            )
            # Neither a local result nor a file named like an exam is official.
            (folder.parent / "round.flavectomy-exam-2.json").write_text(
                json.dumps(opened)
            )
            path = folder / "round-2.json"
            path.write_text(json.dumps(opened))
            self.assertEqual(latest(published), first)
            published["new"] = path
            second = latest(published)
            self.assertEqual(second["l4-laminotomy"], result)
            self.assertEqual(second["l4-flavectomy"]["standings"], opened["standings"])
            self.assertEqual(second["l4-flavectomy"]["set"], "new")
            for kind, change in (
                ("old", dict(drawn="2026-12-02")),
                ("seal", dict(key=None)),
                ("empty", dict(standings=[])),
            ):
                published[kind] = folder / f"{kind}.json"
                published[kind].write_text(json.dumps(dict(opened, **change)))
            self.assertEqual(latest(published), second)
            self.assertEqual(latest(dict(reversed(published.items()))), second)

    def test_a_corrected_verdict_is_counted_beside_the_sealed_ones(self):
        """In the first round six bleeds that `force` missed were not seen as harm."""
        rows = latest(SETS)["l4-laminotomy"]["standings"]
        changed = {r["agent"]: r["corrected"] for r in rows if "corrected" in r}
        self.assertEqual(changed, dict(force=dict(success=1, harm=25)))
        sealed = next(r for r in rows if r["agent"] == "force")
        self.assertEqual((sealed["success"], sealed["harm"]), (1, 19))

    def test_what_two_policies_did_alike_is_corrected_for_each_of_them(self):
        """`touch` and `no_nibble` treated patient x17 alike. Only one of them ends
        otherwise in the corrected code."""
        again = json.loads((ROOT / "benchmarks/flavectomy-2-again.json").read_text())
        for r in latest(SETS)["l4-flavectomy"]["standings"]:
            mine = [x for x in again["episodes"] if x["policy"] == r["agent"]]
            right = {k: sum(x[k] for x in mine) for k in ("success", "harm")}
            told = r.get("corrected", {k: r[k] for k in right})
            self.assertEqual(told, right, r["agent"])

    def test_the_same_registered_file_can_change_from_notice_to_ranked_results(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "flavectomy-2.json"
            published = {"flavectomy-2": path}
            notice = dict(
                task="l4-flavectomy/2", patients=48, seal="test", drawn="2027-01-01"
            )
            path.write_text(json.dumps(notice))
            self.assertEqual(latest(published), {})
            scores = [dict(agent="touch", rank=1, harm=1, score=0.5)]
            path.write_text(json.dumps(dict(notice, key="test", standings=scores)))
            result = latest(published)["l4-flavectomy"]
            self.assertEqual(result["set"], "flavectomy-2")
            self.assertEqual(result["standings"], scores)


class Figure(unittest.TestCase):
    def test_it_is_one_closed_skin_around_a_whole_skeleton(self):
        head, parts = body()
        self.assertEqual(head["format"], "mental-sim.body/1")
        for name, a in parts.items():
            with self.subTest(name):
                n = len(a["at"]) // 3
                self.assertEqual(len(a["normal"]), 3 * n)
                self.assertEqual((len(a["open"]), len(a["region"])), (n, n))
                self.assertEqual(int(a["face"].max()), n - 1)
                long = np.linalg.norm(a["normal"].reshape(-1, 3) / 127.0, axis=1)
                self.assertLess(np.abs(long - 1.0).max(), 0.02)
        skin = parts["skin"]["face"].reshape(-1, 3)
        edges = np.sort(np.concatenate([skin[:, [i, i - 1]] for i in range(3)]), 1)
        _, met = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((met == 2).all())
        skin, bones = (
            parts[k]["at"].reshape(-1, 3) * head["scale_mm"] for k in ("skin", "bones")
        )
        self.assertTrue(1600.0 < np.ptp(skin[:, 2]) < 1800.0)
        # The bones stay inside of the skin.
        self.assertTrue((skin.min(0) < bones.min(0)).all())
        self.assertTrue((bones.max(0) < skin.max(0)).all())

    def test_the_lit_bones_are_the_lumbar_vertebrae(self):
        head, parts = body()
        at = parts["bones"]["at"].reshape(-1, 3) * head["scale_mm"] + head["middle"]
        kind = parts["bones"]["region"]
        self.assertEqual(set(np.unique(kind)), {0, 1, 16, 17, 32})
        lit = at[kind == 1]
        self.assertTrue(900.0 < lit[:, 2].min() < head["regions"]["lumbar"][2])
        self.assertTrue(head["regions"]["lumbar"][2] < lit[:, 2].max() < 1080.0)
        self.assertLess(np.abs(lit[:, 0]).max(), 60.0)

    def test_it_is_credited_where_it_is_shown(self):
        notice = "BodyParts3D, © The Database Center for Life Science"
        for name in ("NOTICE.md", "assets/body/ATTRIBUTION.md"):
            self.assertIn(notice, (ROOT / name).read_text())
        self.assertIn(notice, body()[0]["credit"])
        self.assertIn("BodyParts3D © DBCLS", (HOME / "home.js").read_text())


class Addresses(unittest.TestCase):
    def test_old_ones_lead_where_they_led(self):
        with StudioHTTP(("127.0.0.1", 0), Server) as server:
            server.service = Service.__new__(Service)
            server.service.store = None
            server.service.evaluation = Evaluation()
            thread = Thread(target=server.serve_forever)
            thread.start()

            def ask(path, **data):
                link = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                origin = f"http://127.0.0.1:{server.server_port}"
                head = {"Origin": origin, "Content-Type": "application/json"}
                sent = json.dumps(data) if data else None
                link.request("POST" if data else "GET", path, sent, head)
                r = link.getresponse()
                found = r.status, r.getheader("Content-Type"), r.read()
                link.close()
                return found

            try:
                first, app, older = (ask(p)[2] for p in ("/", "/spine", "/classic"))
                self.assertEqual(len({first, app, older}), 3)
                for path in ("/?page=setup", "/?lab=milling", "/spine?lab=milling"):
                    self.assertEqual(ask(path)[2], app, path)
                for path in ("/?lab=contact", "/spine?lab=contact"):
                    self.assertEqual(ask(path)[2], older, path)
                for name in re.findall(r'(?:src|href)="/([^"]+)"', first.decode()):
                    self.assertEqual(ask("/" + name)[0], 200, name)
                status, mime, sent = ask("/body.bin")
                self.assertEqual((status, mime), (200, "application/octet-stream"))
                self.assertEqual(sent, BODY.read_bytes())
                status, _, sent = ask("/api", op="benches")
                told = json.loads(sent)
                self.assertEqual(
                    [b["id"] for b in told["benches"]], [b.id for b in BENCHES]
                )
                self.assertTrue(told["rounds"]["l4-laminotomy"]["standings"])
                self.assertEqual(
                    told["robots"],
                    json.loads((ROOT / "benchmarks/robots.json").read_text()),
                )
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
