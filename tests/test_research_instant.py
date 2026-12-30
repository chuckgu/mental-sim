"""A substep view must be the state of that integrator tick."""

import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from drillbench.studio.core import Runtime
from drillbench.studio.instant import instant, save, select
from drillbench.studio.instrument import sample_project
from drillbench.studio.observations import sensor
from drillbench.studio.rig import Rig
from scripts.research.robustness import handpiece


class InstantChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Runtime()
        cls.p = cls.e.open("005", "rig_access", 1, rig=Rig())
        cls.doc = dict(project=cls.p, index=0, compare=0, tick=80)

    def test_queue_at_first_crossing_is_preserved(self):
        e = self.e
        p = e.fork(self.p, 0, 39, 66, "lift")
        doc = dict(self.doc, project=p, index=1)
        run = sample_project(e, doc)
        i = select(run, "crossing")
        self.assertEqual(i, 1971)
        a = instant(e, doc, i, arrays=True)
        meta = a["meta"]
        self.assertEqual(meta["sample"], 1971)
        self.assertAlmostEqual(meta["time_s"], 3.942)
        self.assertEqual(
            (meta["step"], meta["request"], meta["applied"]), (40, "lift", "drill")
        )
        self.assertLess(meta["clearance_mm"], 0.0)
        self.assertEqual(meta["tissue_sample"], 1970)
        self.assertAlmostEqual(meta["flow_time_s"], 3.932)
        signals = run["signals"]
        for key in (
            "tip_mm",
            "force_n",
            "axis",
            "target_mm",
            "clearance_mm",
            "cut_mm3",
        ):
            np.testing.assert_allclose(meta[key], signals[key][i], rtol=0, atol=1.0e-10)
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "sample"
            save(a, folder)
            j = json.loads((folder / "instant.json").read_text())
            self.assertEqual(j["digests"]["path"], p["paths"][1]["digest"])
            self.assertEqual(
                (folder / "rgb.png").read_bytes(), base64.b64decode(a["rgb"])
            )
            with np.load(folder / "state.npz", allow_pickle=False) as d:
                np.testing.assert_array_equal(d["tip_mm"], meta["tip_mm"])
                self.assertEqual(len(d["removed"]), round(meta["cut_mm3"] * 27))
            with self.assertRaises(FileExistsError):
                save(a, folder)
        with self.assertRaises(ValueError):
            select(run, "guard")

    def test_thresholds_and_network_alignment(self):
        for k in (-1, 5251, False, 2.5):
            with self.assertRaises(ValueError):
                instant(self.e, self.doc, k)
        for k in (0, 7, 8, 25, 50):
            view = instant(self.e, self.doc, k)
            self.assertEqual(view["meta"]["sample"], k)
            self.assertAlmostEqual(
                view["meta"]["flow_time_s"], 0 if k < 8 else k * 0.002
            )
            if k % 50 == 0:
                expected = sensor(self.e.seek(self.p, 0, k // 50))
                for name in ("depth", "tags", "section", "rgb"):
                    self.assertEqual(view[name], expected[name])

    def test_off_axis_guard_witnesses_are_real_stock_centres(self):
        p = self.e.open("113", "rig_access", 0, rig=handpiece("113", 5))
        doc = dict(self.doc, project=p)
        run = sample_project(self.e, doc)
        i = select(run, "guard")
        seen = run["overlaps"]
        self.assertEqual(len(seen), 29)
        self.assertTrue(
            all(r["source"] == "stock" and not r["commanded"] for r in seen)
        )
        a = instant(self.e, doc, i, arrays=True)
        self.assertTrue(a["meta"]["guard_overlap"])
        self.assertTrue(a["meta"]["witnesses"])
        arrays = np.load(io.BytesIO(a["arrays"]), allow_pickle=False)
        for witness in a["meta"]["witnesses"]:
            self.assertEqual(
                (witness["source"], witness["component"]), ("stock", "shaft")
            )
            ijk = np.rint(
                (witness["xyz_mm"] - arrays["stock_origin"]) / arrays["stock_step"]
            ).astype(int)
            self.assertGreaterEqual(arrays["stock"][tuple(ijk)], 0.5)

    def test_transient_only_between_decisions(self):
        p = self.e.open("111", "rig_access", 0, rig=handpiece("111", 3))
        doc = dict(self.doc, project=p)
        run = sample_project(self.e, doc)
        self.assertFalse(run["signals"]["guard_overlap"][::50].any())
        self.assertEqual(
            [w["sample"] for w in run["overlaps"]], list(range(1151, 1156))
        )
        obs = instant(self.e, doc, select(run, "guard"))["meta"]
        self.assertFalse(obs["commanded_overlap"])
        self.assertEqual(obs["witness_count"], 1)
        centre = obs["witnesses"][0]
        self.assertEqual(centre["section_px"], [302, 386])
        self.assertAlmostEqual(centre["offset_y_mm"], -23 / 3 - obs["tip_mm"][1])
