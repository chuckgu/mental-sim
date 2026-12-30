"""A controller in an unrelated environment needs only a byte stream."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from drillbench.studio.core import Runtime
from drillbench.studio.competition import entry_spec
from drillbench.studio.observations import sensor
from drillbench.studio.sdk import make_entry, example_policy
from drillbench.studio.stream import Reader, reply, FORMAT
from examples.research.client import drive

RUN = [sys.executable, "-m", "drillbench.studio.cli", "stream"]


class PipeFormat(unittest.TestCase):
    def test_exact_single_reply(self):
        self.assertEqual(reply(b'{"id":9,"request":"lift"}', 9), "lift")
        for s in [
            b'{"id":8,"request":"lift"}',
            b'{"id":9.0,"request":"lift"}',
            b'{"id":9,"request":"goal"}',
            b'{"id":9,"request":"lift","extra":true}',
            b'{"id":8,"id":9,"request":"lift"}',
            b'{"id":9,"request":["lift"]}',
            b"\xfe",
            b"{}{}",
            b"false",
        ]:
            with self.subTest(s=s), self.assertRaises(ValueError):
                reply(s, 9)
        with self.assertRaises(ValueError):
            reply(b'{"id":true,"request":"lift"}', 1)

    def test_bounded_pipe_deadline_and_eof(self):
        fd, w = os.pipe()
        try:
            read = Reader(fd, 0.05)
            os.write(w, b"one\ntwo\n")
            self.assertEqual(read.line(), b"one")
            self.assertEqual(read.line(), b"two")
            os.write(w, b"abc")
            with self.assertRaisesRegex(ValueError, "imeout"):
                read.line()
            os.write(w, b"x" * 2048)
            with self.assertRaisesRegex(ValueError, "long"):
                read.line()
        finally:
            os.close(fd)
            os.close(w)
        # A broken, oversized stream is abandoned. Test truncation on a
        # different pipe so unread over-limit bytes cannot hide the EOF.
        fd, w = os.pipe()
        os.write(w, b"partial")
        os.close(w)
        try:
            with self.assertRaisesRegex(ValueError, "closed"):
                Reader(fd, 0.2).line()
        finally:
            os.close(fd)

    def test_broken_client_does_not_create_a_submission(self):
        with TemporaryDirectory() as t:
            out = Path(t) / "bad.json"
            cmd = RUN + ["--track", "quick", "--out", str(out)]
            run = subprocess.run(
                cmd,
                input=b'{"id":2,"request":"lift"}\n',
                capture_output=True,
                timeout=60,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("reply", run.stderr.decode())
            self.assertFalse(out.exists())
            messages = [json.loads(row) for row in run.stdout.splitlines()]
            self.assertEqual([m["type"] for m in messages], ["hello", "observe"])
            self.assertEqual(messages[0]["format"], FORMAT)
            self.assertEqual(messages[1]["id"], 0)
            obs = messages[1]["obs"]
            self.assertEqual(obs["step"], 0)
            self.assertNotIn("rgb_png", obs)
            for field in (
                "case",
                "trial",
                "asset",
                "rig",
                "score",
                "coverage",
                "target",
                "variant",
                "bias",
                "clearance",
                "spill",
                "nerve",
                "depth",
                "tags",
            ):
                self.assertNotIn(field, obs)
                self.assertNotIn(field, messages[1])


class ExternalRunner(unittest.TestCase):
    def test_byte_identical_quick_requests_with_standalone_controller(self):
        with TemporaryDirectory() as t:
            out = Path(t) / "submission file.json"
            got = drive(
                RUN + ["--track", "quick", "--agent", "Lab 외부", "--out", str(out)],
                example_policy,
            )
            value = entry_spec(json.loads(out.read_bytes()))
            self.assertEqual(value, make_entry("quick", "Lab 외부", example_policy))
            self.assertEqual(got["requests"], 420)
            self.assertEqual(got["episodes"], 4)
            self.assertEqual(got["observations"], 424)
            self.assertEqual(got["images"], 0)
            self.assertEqual(len(got["observation_sha256"]), 64)

    def test_camera_timing_and_local_case_output(self):
        with TemporaryDirectory() as t:
            out = Path(t) / "camera.json"
            frames = {}
            visited = []
            finished = []

            def observe(obs):
                visited.append(obs["step"])
                if "rgb_png" in obs:
                    frames[obs["step"]] = obs["rgb_png"]
                return example_policy(obs)

            cmd = RUN + [
                "--case",
                "005",
                "--lag-ms",
                "100",
                "--rgb-every",
                "52",
                "--out",
                str(out),
            ]
            result = drive(cmd, observe, terminal=finished.append)
            self.assertEqual(result["episodes"], 1)
            self.assertEqual(result["observations"], 106)
            self.assertEqual(result["images"], 3)
            self.assertEqual(visited, list(range(105)))
            self.assertEqual(set(frames), {0, 52, 104})
            self.assertEqual(len(finished), 1)
            self.assertTrue(finished[0]["done"])
            self.assertEqual(finished[0]["step"], 105)
            e = Runtime()
            doc = json.loads(out.read_bytes())
            p = doc["project"]
            self.assertEqual(p["lag"], 1)
            self.assertEqual(p["policy"], "recorded")
            self.assertEqual(doc["tick"], 105)
            for i, png in frames.items():
                data = cv2.imdecode(np.frombuffer(base64.b64decode(png), dtype="u1"), 1)
                self.assertEqual(data.shape, (720, 720, 3))
                self.assertEqual(sensor(e.seek(p, 0, i))["rgb"], png)
