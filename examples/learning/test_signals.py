"""The pilot diagnostic is restricted to recorded practice observations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from xml.etree import ElementTree as ET

import numpy as np
import torch

from . import features, signals, study
from .test_protocol import training, verified
from .test_validation import trace


class Signals(unittest.TestCase):
    def test_measures_raw_values_even_below_zero_or_above_one(self):
        teacher = trace(31, 30)
        raw = trace(31)
        raw[:2, 13:15] = [[-0.007, 0.40], [1.001, 0.61]]
        raw[30, 13:15] = [0.137, 0.499]
        row = signals.measure(teacher, raw)
        self.assertEqual(row["series"][0], [0.0, -0.007, 0.40])
        self.assertEqual(row["series"][-1], [3.0, 0.137, 0.499])
        self.assertEqual(row["maximum"], [1.001, 0.61])
        self.assertEqual(row["maximum_s"], [0.1, 0.1])
        self.assertEqual(row["at_teacher"], [0.137, 0.499])
        self.assertEqual(row["first_s"], 0.1)
        self.assertTrue(row["early"])
        self.assertFalse(row["missing"])

    def test_no_report_is_not_a_report_at_the_end(self):
        raw = trace(21)
        raw[-1, 14] = np.nextafter(0.5, 0)
        row = signals.measure(trace(21, 20), raw)
        self.assertIsNone(row["first_s"])
        self.assertTrue(row["missing"])
        raw[-1, 14] = 0.5
        self.assertTrue(signals.measure(trace(21, 20), raw)["timely"])
        with self.assertRaises(ValueError):
            signals.measure(trace(21), raw)

    def test_plot_keeps_both_outputs_and_aligns_the_teacher_at_zero(self):
        raw = trace(321)
        raw[:, 13:15] = np.linspace(-0.002, 0.007, len(raw))[:, None]
        case = signals.measure(trace(321, 320), raw)
        panel = signals.figure(dict(step=20000, threshold=0.5, cases={"p01.2": case}))
        svg = ET.fromstring(panel)
        self.assertIn("p01.2", panel)
        self.assertIn("0.5", panel)
        traces = svg.findall(".//{*}polyline")
        self.assertEqual(len(traces), 2)
        self.assertEqual(len(traces[0].get("points").split()), 321)
        self.assertIn("0.0070", panel)

    def test_selected_checkpoint_unscales_the_first_outputs_before_clipping(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            practice, model = folder / "sample", folder / "pilot"
            verified(practice, True)
            model.mkdir()
            sha = signals.records.hash_file(practice / "verification.json")
            study.fixed(folder / "protocol.json", {"verification": ["train", sha]})
            body = training(miss=True)[study.label(*study.PILOT)]
            study.fixed(model / "training.json", dict(body, batch_size=8))
            for name in ("model.safetensors", "config.json", "normalization.json"):
                (model / name).write_text("fixture")
            study.fixed(
                folder / "pilot.json",
                dict(full=study.fingerprint(model), best_step=body["best_step"]),
            )
            teacher = torch.tensor(trace(51, 50), dtype=torch.float32).repeat((10, 1))
            data = SimpleNamespace(
                actions=teacher, spans=[(i * 51, (i + 1) * 51) for i in range(10)]
            )
            # Seven reports. Raw 0.5 is the boundary, and values must survive
            # inversion even if a downstream controller would clip them.
            raw = teacher.clone()
            raw[:, 13] = -0.25
            raw[7 * 51 :, 14] = 0.0
            actor = SimpleNamespace(
                policy=object(), stats={features.ACTION: dict(mean=0.25, std=0.5)}
            )
            with (
                patch.object(signals.act, "TeacherClone", return_value=actor),
                patch.object(signals.batches, "Frames", return_value=data),
                patch.object(signals.batches, "for_inference", return_value=None),
                patch.object(signals.act, "predict", return_value=(raw - 0.25) / 0.5),
            ):
                result = signals.run(practice, folder, "cpu")
                self.assertEqual((result["missing"], result["timely"]), (3, 7))
                self.assertEqual(result["cases"]["p01.2"]["at_teacher"], [-0.25, 1.0])
                (model / "model.safetensors").write_text("changed")
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    signals.run(practice, folder, "cpu")

    def test_no_nonpractice_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "verification.json").write_text(json.dumps(dict(key="evaluation")))
            with self.assertRaisesRegex(ValueError, "practice"):
                signals.run(path, path, "cpu")
