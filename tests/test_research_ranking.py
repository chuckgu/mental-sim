"""Blindly supplied scores and user paths must never enter a portable ranking."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from drillbench.studio.competition import submission, baselines
from drillbench.studio.ranking import build, verify, specs


class PortableRanking(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.entry = submission(
            "quick", '=7+3|</script><b> "테스트"', [["hold"] * 105 for _ in range(4)]
        )

    def test_invalid_duplicate_and_wrong_track_before_simulation(self):
        with self.assertRaises(ValueError):
            specs("quick", [dict(self.entry, score=99)])
        with self.assertRaises(ValueError):
            specs("stress", [self.entry])
        with self.assertRaises(ValueError):
            specs("quick", [self.entry, self.entry])
        with self.assertRaises(ValueError):
            specs("quick", [dict(self.entry, agent="RIG_GOAL")])
        known = specs(
            "quick", [dict(self.entry, agent="Z"), dict(self.entry, agent="a")]
        )
        self.assertEqual([s["agent"] for s in known], [*baselines("quick"), "a", "Z"])

    def test_rank_resimulate_and_detect_changed_output(self):
        folder = self.root / "standings"
        board = build("quick", [self.entry], folder, workers=4)
        self.assertEqual(len(board["standings"]), 6)
        self.assertEqual(len(board["trials"]), 24)
        role = next(s for s in board["standings"] if not s["reference"])
        self.assertEqual(role["agent"], self.entry["agent"])
        self.assertEqual(role["abandoned"], 4)
        self.assertEqual(role["success"], 0)
        self.assertNotIn("created", role)
        html = (folder / "index.html").read_text()
        self.assertNotIn(str(self.root), html)
        self.assertNotIn("</script><b>", html)
        with (folder / "standings.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertIn("'" + self.entry["agent"], [r["agent"] for r in rows])
        bundle = list((folder / "submissions").glob("*.json"))
        self.assertEqual(len(bundle), 1)
        self.assertEqual(json.loads(bundle[0].read_text()), self.entry)
        self.assertEqual(verify(folder, workers=4)["result_id"], board["result_id"])
        with self.assertRaises(FileExistsError):
            build("quick", [], folder, workers=4)
        (folder / "index.html").write_text(html + "changed")
        with self.assertRaises(ValueError):
            verify(folder, workers=2)
        (folder / "index.html").write_text(html)
        (folder / "notes.txt").write_text("unlisted")
        with self.assertRaises(ValueError):
            verify(folder, workers=2)
        (folder / "notes.txt").unlink()
        bundle[0].unlink()
        bundle[0].symlink_to(folder / "protocol.json")
        with self.assertRaises(ValueError):
            verify(folder, workers=2)
