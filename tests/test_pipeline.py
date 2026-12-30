"""External input and analysis contracts use the same runtime as Studio."""

import csv
import io
import json
import unittest
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from drillbench.studio.core import Runtime
from drillbench.studio.sdk import (
    Bench,
    CSVError,
    read_tape,
    write_tape,
    example_policy,
    make_entry,
)
from drillbench.studio.exchange import bundle, verify_bundle, save_sequence
from drillbench.studio.rig import Rig


class External(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Runtime()
        cls.p = cls.e.open("005", "rig_goal", 0)
        cls.doc = dict(project=cls.p, index=0, compare=0, tick=25)
        cls.rows = cls.e.trace(cls.p, 0)

    def test_csv_is_exact_free_of_hidden_defaults(self):
        actions = [r["request"] for r in self.rows[1:]]
        text = write_tape(actions)
        self.assertEqual(read_tape(text), actions)
        for bad in (
            text + "106,lift\n",
            text.replace("step", "time"),
            text.replace("1,drill", "0,drill", 1),
            text.replace("1,drill", "1,unknown", 1),
            "step,request\n",
            text.replace("1,drill", "1,drill,extra", 1),
        ):
            with self.assertRaises(CSVError):
                read_tape(bad)

    def test_observations_and_forked_queue(self):
        env = Bench(engine=self.e)
        obs = env.reset("005", Rig(bias=0.6), 1)
        self.assertEqual(obs["step"], 0)
        self.assertFalse(
            {
                "score",
                "labels",
                "cut",
                "spill",
                "coverage",
                "bias",
                "limit",
                "case",
                "trial",
                "truth",
                "peak_protected",
            }
            & obs.keys()
        )
        self.assertAlmostEqual(obs["planned_plane"], 22.6)
        obs = env.step("drill")
        self.assertEqual(obs["applied"], "hold")
        obs["position_mm"][2] = 666.0
        self.assertNotEqual(env.observe()["position_mm"][2], 666.0)
        branch = env.fork()
        x = env.step("lift")
        y = branch.step("hold")
        self.assertEqual(x["applied"], "drill")
        self.assertEqual(y["applied"], "drill")
        self.assertNotEqual(env.step("hold")["applied"], branch.step("hold")["applied"])
        with self.assertRaises(ValueError):
            env.project()
        env.reset("005", Rig(), 0)
        for r in self.rows[1:]:
            env.step(r["request"])
        p = env.project()
        self.assertEqual(p["paths"], self.p["paths"])
        with self.assertRaises(RuntimeError):
            env.step("hold")

    def test_bundle_geometry_and_ground_truth(self):
        archive = bundle(self.e, self.doc)
        self.assertTrue(verify_bundle(archive))
        with ZipFile(io.BytesIO(archive)) as z:
            frame = json.loads(z.read("frame.json"))
            self.assertEqual(frame["step"], 25)
            with np.load(io.BytesIO(z.read("state.npz")), allow_pickle=False) as a:
                self.assertEqual(a["stock"].shape, a["initial"].shape)
                self.assertEqual(
                    int((a["initial"] != a["stock"]).sum()), self.rows[25]["cells"]
                )
                self.assertEqual(a["poses"].shape, (8, 7))
                self.assertEqual(a["tissue_xyz"].shape[1], 3)
                self.assertGreater(len(a["faces"]), 500)
            self.assertEqual(
                read_tape(z.read("commands.csv").decode()),
                [r["request"] for r in self.rows[1:]],
            )
            rows = list(csv.DictReader(io.StringIO(z.read("trace.csv").decode())))
            self.assertEqual(len(rows), 106)
            self.assertAlmostEqual(float(rows[25]["cut"]), self.rows[25]["cut"])
            rgb = cv2.imdecode(np.frombuffer(z.read("rgb.png"), np.uint8), -1)
            self.assertEqual(rgb.shape, (720, 720, 3))
            self.assertEqual(
                self.e.validate(json.loads(z.read("project.json"))["project"])[0],
                self.rows,
            )
        with self.assertRaises(ValueError):
            verify_bundle(archive[:2400])

    def test_sequence_transfer_does_not_change_score(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example"
            save_sequence(self.e, self.doc, path, [0, 6, 7])
            self.assertEqual(len(list((path / "depth").glob("*.png"))), 3)
            frames = json.loads((path / "index.json").read_text())
            self.assertEqual([r["tick"] for r in frames["frames"]], [0, 6, 7])
            self.assertEqual(frames["digest"], self.p["paths"][0]["digest"])
            self.assertEqual(Runtime().validate(self.p)[0], self.rows)
            with self.assertRaises(ValueError):
                save_sequence(self.e, self.doc, path, [2, 1])

    def test_custom_entry(self):
        d = make_entry("quick", "SDK v1", example_policy, engine=self.e)
        self.assertEqual(len(d["rollouts"]), 4)
        for row in d["rollouts"]:
            self.assertEqual(len(row["actions"]), 105)
            self.assertIn("drill", row["actions"])
