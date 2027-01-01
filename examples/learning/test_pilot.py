"""Exercise the real training order and checkpoint locks with a CPU stand-in."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import convert, study, validation
from .test_protocol import entrants, training, verified


class Pilot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.folder = Path(tmp.name) / "models"
        verified(self.data, False)
        verified(convert.practice_path(self.data), True)
        self.steps = []
        self.bad = False
        self.errors = [0.31, 0.201, 0.20, 0.22]
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(study.batches, "Frames", return_value=object()))
        self.enterContext(patch.object(study.act, "fit", side_effect=self.fit))

    def test_time_target_stops_after_one_pilot_even_if_gate_passes(self):
        self.timed = True
        with patch.object(study, "test_policy") as play:
            for stage in ("train", "practice", "evaluation"):
                with self.assertRaisesRegex(ValueError, "pilot"):
                    study.run(self.data, self.folder, "cpu", stage, timed=True)
            self.assertTrue(
                study.run(self.data, self.folder, "cpu", "pilot", timed=True)
            )
            self.assertEqual(self.steps, [(100, True, 40000)])
            play.assert_not_called()

    def fit(self, train, dst, n, *, steps, device, past, practice, keep_short, timed):
        self.assertEqual(timed, getattr(self, "timed", False))
        self.assertEqual(keep_short, (n, past) == study.PILOT)
        self.assertIsNotNone(practice)
        self.steps.append((n, past, steps))
        result = training(self.bad)[study.label(n, past)]
        checks = []
        for row, error in zip(result["checks"], self.errors, strict=True):
            rows = [dict(t, motion_error=2 * error) for t in row["trials"]]
            checks.append(dict(validation.metrics(rows), step=row["step"]))

        def save(path, stop):
            series = [c for c in checks if c["step"] <= stop]
            chosen = min(series, key=lambda c: c["score"])["step"]
            path.mkdir()
            for key in ("normalization.json", "config.json"):
                (path / key).write_text("{}")
            (path / "model.safetensors").write_text(str(chosen))
            study.fixed(
                path / "training.json",
                dict(result, checks=series, steps=stop, best_step=chosen),
            )

        save(dst, steps)
        if keep_short:
            save(dst / "short", 20_000)

    def read(self, name):
        return json.loads((self.folder / name).read_text())

    def stage(self, through):
        return study.run(self.data, self.folder, "cpu", through)

    def test_pilot_miss_prevents_any_more_training_or_rollouts_on_retry(self):
        self.bad = True
        with patch.object(study, "test_policy") as play:
            self.assertFalse(self.stage("pilot"))
            self.assertFalse(self.stage("evaluation"))
            play.assert_not_called()
        self.assertEqual(self.steps, [(100, True, 40_000)])
        self.assertEqual(self.read("pilot.json")["sizes"], [])
        self.assertEqual(self.read("validation.json")["pilot"]["timely"], 7)
        self.assertFalse((self.folder / "selection.json").exists())

    def test_short_uses_earlier_weights_and_never_trains_pilot_twice(self):
        self.assertTrue(self.stage("pilot"))
        self.assertEqual(self.steps, [(100, True, 40_000)])
        self.assertEqual(self.read("pilot.json")["best_step"], 30_000)
        self.assertTrue(self.stage("train"))
        self.assertTrue(self.stage("train"))
        self.assertEqual(len(self.steps), 6)
        self.assertEqual([s[2] for s in self.steps[1:]], [20_000] * 5)
        name = study.label(*study.PILOT)
        self.assertEqual(self.read("validation.json")["best"][name]["step"], 20_000)
        self.assertEqual(
            study.fingerprint(self.folder / name),
            study.fingerprint(self.folder / "pilot/short"),
        )
        self.assertNotEqual(
            (self.folder / name / "model.safetensors").read_bytes(),
            (self.folder / "pilot/model.safetensors").read_bytes(),
        )
        self.assertEqual(len(self.read("curve.json")[name]["checks"]), 2)
        self.assertEqual(len(self.read("pilot/curve.json")[name]["checks"]), 4)

    def test_full_uses_score_at_20k_not_minimum_through_20k(self):
        self.errors = [0.20, 0.22, 0.20, 0.28]
        group = entrants()

        def play(folder, n, device, practice, past):
            self.assertTrue(practice)
            self.assertNotEqual(n, 50)
            study.fixed(
                folder / (study.label(n, past) + ".practice-2.json"),
                dict(episodes=group[n, past]),
            )

        with (
            patch.object(study, "test_policy", side_effect=play) as simulate,
            patch.object(study, "review"),
        ):
            self.assertTrue(self.stage("practice"))
        self.assertEqual(simulate.call_count, 4)
        self.assertEqual(len(self.steps), 4)
        self.assertEqual(self.read("pilot.json")["best_step"], 10_000)
        self.assertEqual(self.read("pilot.json")["sizes"], [25, 100])
        self.assertTrue(all(n != 50 and steps == 40_000 for n, _, steps in self.steps))
        self.assertEqual(set(self.read("selection.json")["paired"]), {"25", "100"})
        self.assertEqual(len(self.read("curve.json")), 4)

    def test_altered_prefix_stops_before_the_next_fit(self):
        self.assertTrue(self.stage("pilot"))
        (self.folder / "pilot/short/model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pilot.json"):
            self.stage("train")
        self.assertEqual(len(self.steps), 1)
