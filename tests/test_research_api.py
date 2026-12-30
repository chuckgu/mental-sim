"""Contracts of the local research client, including error and replay paths."""

import base64
import http.client
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest

import cv2
import numpy as np

from drillbench.studio.rig import Rig
from drillbench.studio.serve import Service, Server, StudioHTTP


class ResearchAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = StudioHTTP(("127.0.0.1", 0), Server)
        cls.service = Service(Path(cls.tmp.name))
        cls.server.service = cls.service
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host = f"127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        cls.service.close()
        cls.tmp.cleanup()

    def request(self, body=None, path="/api", headers=None):
        h = {
            "Host": self.host,
            "Origin": "http://" + self.host,
            "Content-Type": "application/json",
        }
        h.update(headers or {})
        http = http_client(self.host)
        try:
            http.request(
                "GET" if body is None else "POST",
                path,
                None
                if body is None
                else body
                if type(body) is bytes
                else json.dumps(body),
                h,
            )
            res = http.getresponse()
            return res.status, res.read(), dict(res.getheaders())
        finally:
            http.close()

    def api(self, op, status=200, **params):
        code, body, _ = self.request(dict(op=op, **params))
        self.assertEqual(code, status, body[:240])
        return json.loads(body)

    def test_loopback_rules(self):
        self.assertEqual(self.request(path="/status.json")[0], 200)
        self.assertEqual(
            self.request(path="/status.json", headers={"Host": "invalid"})[0], 403
        )
        for path in (
            "/.env",
            "/assets/v9/005.npz",
            "/../README.md",
            "/workspace.db",
            "/data/",
            "//localhost/005.json",
        ):
            self.assertEqual(self.request(path=path)[0], 404)
        for header in (
            {"Origin": "null"},
            {"Origin": "https://127.0.0.1"},
            {"Host": "bad:8780"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            self.assertEqual(self.request({"op": "status"}, headers=header)[0], 403)
        for body in (
            b'{"op":"status","op":"status"}',
            b'{"op":"status","x":NaN}',
            b'{"op":""}',
            b'""',
            b"[]",
        ):
            self.assertEqual(self.request(body)[0], 400)
        self.assertEqual(self.request(b"x" * 65537)[0], 413)
        status, body, headers = self.request(path="/classic")
        self.assertEqual(status, 200)
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertNotIn(b"/home/", body)

    def test_contact_response_never_overwrites_the_parent(self):
        from scripts.research.robustness import handpiece

        frame = self.api(
            "open",
            case="111",
            policy="rig_access",
            lag=0,
            tick=24,
            rig=handpiece("111", 3).data(),
        )
        doc = {k: frame[k] for k in ("project", "tick", "index", "compare")}
        self.api("contact", status=400, document=doc, density=True)
        self.api("contact", status=400, document=doc, density=82)
        pair = self.api("contact", document=doc, density=27)
        self.assertEqual(pair["report"]["first_contact_sample"], 1151)
        self.assertEqual(len(pair["series"]["tip_delta_mm"]), 5251)
        self.assertGreater(max(pair["series"]["moment_nm"]), 0.0)
        self.assertEqual(self.api("seek", **doc)["project"], doc["project"])

    def test_local_intervention_preserves_queued_motion(self):
        frame = self.api(
            "open", case="005", policy="rig_access", lag=1, tick=30, rig=Rig().data()
        )
        doc = {k: frame[k] for k in ("project", "tick", "index", "compare")}
        self.api("intervene", status=400, document=doc, at=105)
        self.api("intervene", status=400, document=doc, rule="unknown")
        result = self.api("intervene", document=doc, at=30)
        self.assertEqual(result["report"]["outcome"], "prevented")
        a, b = result["clearance"]["original"], result["clearance"]["alternative"]
        self.assertEqual(len(a), 5251)
        self.assertEqual(a[:1551], b[:1551])
        self.assertNotEqual(a, b)
        proof = self.api("seek", **result["document"])
        self.assertEqual((proof["index"], proof["compare"]), (1, 0))

    def test_inspect_frame_sensor_and_storage(self):
        rig = Rig(tilt_x=2, shape="oval", tcp=225)
        header = dict(case="005", rig=rig.data())
        preview = self.api("inspect", **header)
        self.assertEqual(preview["status"], "ok")
        self.assertEqual(len(preview["pose"]), 8)
        bad = dict(case="005", rig=Rig(base_y=-400).data())
        self.assertEqual(self.api("inspect", **bad)["reason"], "unreachable")
        self.assertEqual(
            self.api("open", status=422, tick=0, lag=0, policy="rig_access", **bad)[
                "error"
            ],
            "unreachable",
        )
        frame = self.api("open", tick=29, policy="rig_goal", lag=0, **header)
        self.assertEqual(frame["tick"], 29)
        doc = {k: frame[k] for k in ("project", "tick", "index", "compare")}
        m = self.api("frame", **doc)
        self.assertNotIn("trace", m)
        self.assertEqual(m["scope"], frame["scope"])
        self.assertEqual(m["stats"]["tool_aspect"], 1.3)
        self.assertEqual(m["pose"], frame["pose"])
        channels = self.api("sensor", **doc)
        sample = self.api("instant", document=doc, sample=1450)
        self.assertEqual(sample["meta"]["step"], 29)
        self.assertEqual(sample["rgb"], channels["rgb"])
        self.assertEqual(sample["section"], channels["section"])
        self.assertEqual(set(sample), {"meta", "rgb", "section"})
        self.api("instant", status=400, document=doc, sample=False)
        self.api("instant", status=400, document=doc, sample=5251)

        def decode(k):
            return cv2.imdecode(
                np.frombuffer(base64.b64decode(channels[k]), dtype=np.uint8), -1
            )

        tags = decode("tags")
        depth = decode("depth")
        self.assertEqual(depth.shape, tags.shape)
        self.assertEqual(depth.dtype, np.uint16)
        self.assertGreater(np.count_nonzero(depth), 100)
        # At 2.9 s the rotating head is inside the stock. Only its shaft is visible.
        self.assertIn(92, np.unique(tags))
        self.assertNotIn(91, np.unique(tags))
        self.assertEqual(frame["stats"]["tip_px"], 0)
        channels = self.api("sensor", **dict(doc, tick=5))
        self.assertIn(91, np.unique(decode("tags")))
        self.assertEqual(self.api("report", **doc)["scores"], frame["scores"])
        d = self.api("save", document=doc, title="Pilot", notes="테스트")
        self.assertEqual(self.api("project", id=d["id"])["document"], doc)
        self.api("save", document=doc, title="New", notes="", id=d["id"], revision=1)
        self.api(
            "save",
            status=409,
            document=doc,
            title="Old",
            notes="",
            id=d["id"],
            revision=1,
        )
        self.api("archive", id=d["id"], revision=2, archived=True)
        self.assertEqual(len(self.api("projects", archived=True)["items"]), 1)
        doc["project"]["paths"][0]["digest"] = "bad"
        self.api("save", status=400, document=doc, title="bad", notes="")

    def test_control_cannot_change_original(self):
        a = self.api("open", case="005", policy="rig_access", lag=0, tick=0, focus=True)
        self.assertEqual(a["tick"], 85)
        doc = {k: a[k] for k in ("project", "tick", "index", "compare")}
        b = self.api("control", **doc)
        self.assertEqual(b["scores"][0], a["scores"][0])
        self.assertEqual(b["scores"][1]["cut"], 0)
        self.assertEqual(b["index"], 0)
        self.assertEqual(b["compare"], 1)

    def test_heat_control_preserves_path_and_rinse_with_latency(self):
        a = self.api("open", case="005", policy="rig_heat", lag=1, tick=0, focus=True)
        doc = {k: a[k] for k in ("project", "tick", "index", "compare")}
        b = self.api("control", **doc)
        self.assertEqual(b["project"]["paths"][0], a["project"]["paths"][0])
        self.assertEqual(b["trace"], a["trace"])
        self.assertEqual(b["fields"]["y_mm"], b["stats"]["y"])
        self.assertEqual(len(b["fields"]["edges"]), 24)
        self.assertGreater(b["trace"][-1]["peak_heat"], 0)
        self.assertEqual(b["other"][-1]["peak_heat"], 0)
        self.assertLess(b["trace"][-1]["leak"], b["other"][-1]["leak"])
        self.assertEqual(sum(row["request"] == "heat" for row in b["trace"]), 8)
        for first, second in zip(b["trace"], b["other"], strict=True):
            self.assertEqual(
                second["request"],
                "hold" if first["request"] == "heat" else first["request"],
            )
            for field in [
                "x",
                "y",
                "z",
                "cut",
                "spill",
                "ligament_load",
                "openings",
                "tool",
            ]:
                self.assertEqual(first[field], second[field])
        repeat = self.api("control", **{k: b[k] for k in doc})
        self.assertEqual(repeat["project"], b["project"])
        self.assertEqual(repeat["compare"], 1)


http_client = http.client.HTTPConnection
