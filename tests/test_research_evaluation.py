from http.client import HTTPConnection
import json
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from zipfile import ZipFile

from drillbench.studio.catalog import Missing
from drillbench.studio.evaluation import CORRECTED, SETS, SHIPPED, Evaluation
from drillbench.studio.evaluation import lit, moments
from drillbench.studio.directives import check


def row(t, z, removed, **more):
    """One line of the referee's record, 0.1 s apart, everything in order."""
    base = dict(
        time_s=t,
        tip_mm=[0.0, 0.0, z],
        rpm=80000.0,
        load_n=0.5,
        still_n=3.0,
        deep_mm=None,
        removed_mm3=removed,
        blind_s=0.0,
        transmission=[1.0, 1.0, 1.0],
        floor_visible=None,
        opened_mm2=0.0,
        pressure_mmhg=15.0,
        blood_ml_min=0.0,
        suction_ml_min=190.0,
        height_cm=50.0,
        command=dict(water=dict(irrigation=True, valve=True), note="cut 0.75"),
    )
    return {**base, **more}


def dura():
    """Opens at 0.3 s, looks at 0.5 s, cuts on at 0.7 s and says ligament."""
    seen = dict(opened_mm2=2.0, floor_visible=0.8)
    return [
        row(0.0, 1.6, 0.0),
        row(0.1, 0.0, 1.0),
        row(0.2, -3.0, 2.0),
        row(0.3, -4.0, 3.0, deep_mm=0.1, **seen),
        row(0.4, -2.0, 3.0, **seen),
        row(0.5, 5.0, 3.0, **seen),
        row(0.6, -4.0, 3.0, **seen),
        row(0.7, -4.5, 4.0, **seen),
        row(0.8, 5.0, 4.0, report=dict(outcome="opened", tissue="ligament"), **seen),
    ]


class Moments(unittest.TestCase):
    def test_an_instruction_is_broken_when_the_wrong_step_is_taken(self):
        m = moments(dura(), "dura")
        when = {k: (v["since_s"], v["broken_s"]) for k, v in m.items()}
        self.assertEqual(when["touch"], (0.1, None))
        self.assertEqual(when["look"], (0.3, None))
        # Broken by the cut after the look, not by the report at the end.
        self.assertEqual(when["dura"], (0.3, 0.7))
        self.assertEqual(when["release"], (0.8, 0.8))
        self.assertEqual(when["draw"], (None, None))
        for name, state in check(dura(), "dura").items():
            self.assertEqual({k: m[name][k] for k in state}, state)

    def test_a_covered_floor_is_broken_at_the_next_cut(self):
        rows = [dict(r, floor_visible=0.0) if r["opened_mm2"] else r for r in dura()]
        self.assertEqual(moments(rows, "ligament")["draw"]["broken_s"], 0.7)

    def test_a_burr_that_brushes_the_wall_on_its_way_out_does_not_cut_on(self):
        rows = dura()
        for r in rows[6:]:
            r["removed_mm3"] += 0.05  # at 5 mm, on the way up
        rows[6]["tip_mm"] = [0.0, 0.0, 6.0]
        left = [*rows[:7], dict(rows[7], tip_mm=[0.0, 0.0, 7.0], removed_mm3=3.07)]
        left[-1]["report"] = dict(outcome="handoff", tissue="dura")
        found = check(left, "dura")
        self.assertEqual(found["dura"]["value"], 0.0)
        self.assertFalse(found["dura"]["broken"] or found["draw"]["applied"])
        # Once it is back down and cuts, all that is gone since the lift counts.
        m = moments(rows, "dura")["dura"]
        self.assertEqual(m["broken_s"], 0.7)
        self.assertAlmostEqual(m["value"], 1.05)

    def test_a_veil_is_broken_after_half_a_second_of_cutting(self):
        rows = [row(0.0, 1.6, 0.0)]
        for k in range(1, 12):
            light = [0.3] * 3 if k > 2 else [1.0] * 3
            dark = 0.1 * max(0, k - 3)
            rows.append(row(k / 10, 0.0, float(k), transmission=light, blind_s=dark))
        # It falls at 0.3 s. The first interval under it ends at 0.4 s.
        m = moments(rows, "ligament")["clear"]
        self.assertEqual((m["since_s"], m["broken_s"]), (0.4, 0.9))


def results(folder):
    """One recorded episode, and a table that also names one kept elsewhere."""
    body = dict(
        case="c01",
        policy="careful",
        checksum="a" * 64,
        hidden=dict(below="dura", thickness_mm=6.0),
        summary=dict(verdict="wrong_tissue", task="l4-laminotomy/1"),
        trace=dura(),
        seen=["x"] * 9,
        film="c01-careful.zip",
    )
    (folder / "c01-careful.json").write_text(json.dumps(body))
    with ZipFile(folder / "c01-careful.zip", "w") as z:
        z.writestr("0003.jpg", b"picture")
    with ZipFile(lit(folder, "c01", "careful"), "w") as z:
        z.writestr("0003.jpg", b"lit")
    line = dict(case="c01", record="a" * 16)
    lines = [dict(line, policy=p) for p in ("careful", "force")]
    write(folder / "table.json", lines)
    return body, serving(folder)


def serving(folder):
    return Evaluation(folder, dict(evaluation=folder / "table.json"))


def write(path, lines, code="one"):
    """A table with the parts that the page merges."""
    table = dict(
        task="l4-laminotomy/1",
        profile=dict(code=code),
        cases={x["case"]: dict(below="dura") for x in lines},
        policies={x["policy"]: dict(success=0) for x in lines},
        episodes=lines,
    )
    path.write_text(json.dumps(table))


class Folder(unittest.TestCase):
    def test_only_published_records_are_served(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            body, e = results(folder)

            self.assertEqual([x["here"] for x in e.board()["episodes"]], [True, False])
            r = e.episode("c01", "careful")
            self.assertEqual(r["frames"], 9)
            self.assertEqual({len(v) for v in r["series"].values()}, {9})
            self.assertAlmostEqual(r["series"]["left_mm"][3], 6.0 - 1.65 - 4.0)
            json.dumps(r, allow_nan=False)
            self.assertEqual(e.frame("c01", "careful", 3), b"picture")
            # Beside it the same moment as laminotomy_film.py drew it.
            self.assertTrue(r["lit"])
            self.assertEqual(e.frame("c01", "careful", 3, True), b"lit")
            for case, policy in (("c01", "force"), ("c02", "careful"), ("..", "table")):
                with self.assertRaises(Missing):
                    e.episode(case, policy)
            for k in (-1, 9):
                with self.assertRaises(Missing):
                    e.frame("c01", "careful", k)
            lit(folder, "c01", "careful").unlink()
            self.assertFalse(e.episode("c01", "careful")["lit"])
            with self.assertRaises(Missing):
                e.frame("c01", "careful", 3, True)

            # A record that was changed or run again is not the published one.
            body["checksum"] = "b" * 64
            (folder / "c01-careful.json").write_text(json.dumps(body) + "\n")
            with self.assertRaisesRegex(ValueError, "not the one in the table"):
                e.episode("c01", "careful")
            with self.assertRaises(Missing):
                Evaluation(folder, dict(evaluation=folder / "none.json")).board()

    def test_own_policies_stand_beside_the_published_ones(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            body, e = results(folder)
            b = e.board()
            self.assertEqual((b["mine"], b["sets"]), ([], ["evaluation"]))
            with self.assertRaises(Missing):
                e.board("practice")

            mine = dict(body, policy="lab-v1", film=None, checksum="c" * 64)
            for case in ("c01", "p03"):
                (folder / f"{case}-lab-v1.json").write_text(
                    json.dumps(dict(mine, case=case))
                )
            own = [dict(case="c01", policy="lab-v1", record="c" * 16)]
            write(folder / "lab-v1.evaluation.json", own, code="two")
            write(folder / "lab-v1.practice.json", [dict(own[0], case="p03")])
            b = e.board()
            self.assertEqual(b["policies"].keys(), {"careful", "force", "lab-v1"})
            self.assertEqual((b["mine"], b["other"]), (["lab-v1"], ["lab-v1"]))
            self.assertEqual(b["sets"], ["evaluation", "practice"])
            self.assertEqual(b["episodes"][-1], dict(own[0], here=True))
            # Until that code has repeated the published episodes bit for bit.
            public = json.loads((folder / "table.json").read_text())
            public["repeated"] = [dict(profile=dict(code="two"), episodes=[])]
            (folder / "table.json").write_text(json.dumps(public))
            self.assertEqual(e.board()["other"], [])
            b = e.board("practice")
            self.assertEqual((list(b["cases"]), b["other"]), (["p03"], []))
            self.assertEqual(e.episode("p03", "lab-v1")["frames"], 0)

            # A participant can look at practice before any table is published.
            (folder / "table.json").unlink()
            (folder / "lab-v1.evaluation.json").unlink()
            b = e.board()
            self.assertEqual((b["set"], b["sets"]), ("practice", ["practice"]))
            self.assertEqual(b["mine"], ["lab-v1"])
            (folder / "lab-v1.practice.json").unlink()
            self.assertEqual(e.sets(), [])
            with self.assertRaises(Missing):
                e.board()

    def test_the_orders_of_a_model_come_with_its_reasons(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            _, e = results(folder)
            self.assertEqual(e.episode("c01", "careful")["orders"], [])
            deep = dict(order="cut", depths_mm=[9])
            talk = [
                dict(time_s=0.0, order=None, answer=dict(order="touch", why="first")),
                dict(time_s=2.2, order="touch", answer=deep),
                dict(time_s=2.2, order="cut", refused="too deep", answer=None),
            ]
            (folder / "c01-careful.orders").write_text(json.dumps(talk))
            orders = e.episode("c01", "careful")["orders"]
            self.assertEqual([o["time_s"] for o in orders], [0.0, 2.2, 2.2])
            self.assertEqual(orders[0]["order"], dict(order="touch"))
            self.assertEqual([o["why"] for o in orders], ["first", "", ""])
            self.assertEqual([o["refused"] for o in orders], [None, "too deep", None])
            self.assertEqual([o["order"] for o in orders[1:]], [deep, {}])

    def test_the_newest_version_of_the_task_opens_first(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            body, e = results(folder)
            (folder / "c01.2-careful.json").write_text(
                json.dumps(dict(body, case="c01.2", checksum="d" * 64))
            )
            line = dict(case="c01.2", policy="careful", record="d" * 16)
            write(folder / "second.json", [line], code="two")
            e.published = {**e.published, "evaluation-2": folder / "second.json"}
            self.assertEqual(e.sets(), ["evaluation-2", "evaluation"])
            self.assertEqual(list(e.board()["cases"]), ["c01.2"])
            self.assertEqual(list(e.board("evaluation")["cases"]), ["c01"])
            # One folder holds the records of both.
            for case in ("c01", "c01.2"):
                self.assertEqual(e.episode(case, "careful")["case"], case)

    def test_the_page_reads_them_over_http(self):
        from drillbench.studio.serve import Server, Service, StudioHTTP

        with (
            TemporaryDirectory() as name,
            StudioHTTP(("127.0.0.1", 0), Server) as server,
        ):
            # Without CT data and workspace. The results need neither.
            server.service = Service.__new__(Service)
            server.service.store = None
            server.service.evaluation = results(Path(name))[1]
            thread = Thread(target=server.serve_forever)
            thread.start()

            def ask(path, **data):
                link = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                origin = f"http://127.0.0.1:{server.server_port}"
                head = {"Origin": origin, "Content-Type": "application/json"}
                if data:
                    link.request("POST", path, json.dumps(data), head)
                else:
                    link.request("GET", path)
                r = link.getresponse()
                body = r.read()
                link.close()
                return r.status, r.getheader("Content-Type").split(";")[0], body

            try:
                for path in ("/evaluation", "/evaluation.js", "/evaluation.css"):
                    self.assertEqual(ask(path)[0], 200)
                film = "/evaluation/c01/careful/"
                self.assertEqual(ask(film + "3.jpg"), (200, "image/jpeg", b"picture"))
                self.assertEqual(ask(film + "3.lit.jpg"), (200, "image/jpeg", b"lit"))
                for bad in ("9.jpg", "-1.jpg", "3.png", "3.lit", ".lit.jpg", "../3.jpg", "3.jpg/x"):
                    self.assertEqual(ask(film + bad)[0], 404)
                self.assertEqual(ask("/evaluation/c01/force/3.jpg")[0], 404)
                board = json.loads(ask("/api", op="evaluation")[2])
                self.assertEqual(len(board["directives"]), 6)
                sets = json.loads(ask("/api", op="evaluation-sets")[2])
                self.assertEqual(sets, dict(sets=["evaluation"]))
                want = dict(op="evaluation-episode", case="c01", policy="careful")
                self.assertEqual(json.loads(ask("/api", **want)[2])["frames"], 9)
                self.assertEqual(ask("/api", **{**want, "case": "../c01"})[0], 404)
            finally:
                server.shutdown()
                thread.join()


class Shipped(unittest.TestCase):
    """What a computer without a GPU finds after `git clone`."""

    def test_a_pair_that_ends_differently_can_be_replayed(self):
        import cv2 as cv
        import numpy as np

        from scripts.research.laminotomy_report import episode

        with TemporaryDirectory() as name:
            e, found = Evaluation(name), []
            good, bad = (True, False), (False, True)
            pairs = {  # The page opens with the first.
                None: {("c13.4", "follow"): good, ("c13.4", "still"): bad},
                "evaluation-2": {("c13.2", "careful"): good, ("c13.2", "force"): bad},
                "exam-4": {("x08.4", "follow"): good, ("x08.4", "go_on"): bad},
            }
            for kind, pair in pairs.items():
                lines = [x for x in e.board(kind)["episodes"] if x["here"]]
                ends = {(x["case"], x["policy"]): x for x in lines}
                ends = {k: (x["success"], x["harm"]) for k, x in ends.items()}
                self.assertEqual(ends, pair)
                found += lines
            for x in found:
                key = x["case"], x["policy"]
                r = e.episode(*key)
                # After a contact there is a last moment, but no more picture.
                more = r["summary"]["report"] is None
                self.assertEqual(len(r["series"]["time_s"]), r["frames"] + more)
                for k in (0, r["frames"] - 1):
                    data = np.frombuffer(e.frame(*key, k), np.uint8)
                    self.assertEqual(cv.imdecode(data, 1).shape, (360, 360, 3))
                with self.assertRaises(Missing):
                    e.frame(*key, r["frames"])
                # The record itself, not a picture of it, leads to the published line.
                record = json.loads((SHIPPED / f"{key[0]}-{key[1]}.json").read_text())
                # A round keeps what its sealed code told of an operation.
                now = dict(episode(record), here=True)
                self.assertEqual({k: now[k] for k in x}, x)
                later = now.keys() - x.keys()
                self.assertTrue(not later or key[0].startswith("x"), later)

    def test_a_wrong_verdict_of_a_sealed_round_has_the_right_one_beside_it(self):
        found = []
        with TemporaryDirectory() as name:
            e = Evaluation(name)
            for kind in e.sets():
                sealed = json.loads(SETS[kind].read_text())["episodes"]
                lines = e.board(kind)["episodes"]
                for old, x in zip(sealed, lines, strict=True):
                    self.assertEqual({k: x[k] for k in old}, old)
                    now = x.get("corrected", old)
                    self.assertEqual(now.keys(), old.keys())
                    if changed := {k: v for k, v in now.items() if v != old[k]}:
                        whose = {k: x[k] for k in ("record", "case", "policy")}
                        found.append(dict(whose, changed=changed))
        key = itemgetter("record")
        published = json.loads(CORRECTED.read_text())
        self.assertEqual(sorted(found, key=key), sorted(published, key=key))

    def test_a_table_can_be_judged_again_from_the_records(self):
        from scripts.research import laminotomy_report as report

        table = json.loads(SETS["evaluation-4"].read_text())
        lines = [x for x in table["episodes"] if x["case"] == "c13.4"]
        lines = [x for x in lines if x["policy"] in ("follow", "still")]
        old = dict(table, episodes=[dict(x, harm=not x["harm"]) for x in lines])
        new = report.rejudged(old, Path("nowhere"), SHIPPED)
        self.assertEqual(new["episodes"], lines)
        self.assertEqual(new["profile"], table["profile"])
        self.assertEqual(new["policies"]["still"]["harm"], 1)
        self.assertEqual(
            sorted(report.changed(old, new)),
            ["c13.4-follow harm: True -> False", "c13.4-still harm: False -> True"],
        )
        old["episodes"][0]["steps"] = "another"
        with self.assertRaisesRegex(ValueError, "another episode"):
            report.rejudged(old, SHIPPED)
        with self.assertRaisesRegex(FileNotFoundError, "c13.4-"):
            report.rejudged(old, Path("nowhere"))

    def test_recordings_of_this_computer_come_first(self):
        with TemporaryDirectory() as name:
            folder, shipped = Path(name) / "own", Path(name) / "shipped"
            for place in (folder, shipped):
                place.mkdir()
                results(place)
            with ZipFile(shipped / "c01-careful.zip", "w") as z:
                z.writestr("0003.jpg", b"shipped")
            tables = dict(evaluation=folder / "table.json")
            e = Evaluation(folder, tables, shipped)
            self.assertEqual(e.frame("c01", "careful", 3), b"picture")
            (folder / "c01-careful.json").unlink()
            self.assertEqual(e.frame("c01", "careful", 3), b"shipped")
            (shipped / "c01-careful.json").unlink()
            self.assertFalse(any(x["here"] for x in e.board()["episodes"]))


if __name__ == "__main__":
    unittest.main()
