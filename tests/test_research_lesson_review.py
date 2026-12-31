"""Check ACT replay links against the published pair and simultaneous misses."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import parse_qs, urlparse

from drillbench.studio.evaluation import Evaluation
from scripts.research import lesson_review


class ReplayIndex(unittest.TestCase):
    def test_shipped_pair_uses_the_same_time_as_the_viewer(self):
        with TemporaryDirectory() as tmp:
            viewer = Evaluation(folder=Path(tmp))
            good = viewer.episode("c13.2", "careful")
            bad = viewer.episode("c13.2", "force")
            good_link = lesson_review.link("evaluation-2", good)
            bad_link = lesson_review.link("evaluation-2", bad)
            self.assertFalse(good_link["first"])
            self.assertIsNone(good_link["time_s"])
            self.assertNotIn("t", parse_qs(urlparse(good_link["path"]).query))
            self.assertEqual(bad_link["first"], ["look"])
            self.assertEqual(bad_link["time_s"], bad["directives"]["look"]["broken_s"])
            url = urlparse(bad_link["path"])
            self.assertEqual(url.path, "/evaluation")
            self.assertEqual(
                parse_qs(url.query),
                {
                    "set": ["evaluation-2"],
                    "a": ["force"],
                    "case": ["c13.2"],
                    "t": ["23.1"],
                },
            )
            self.assertNotIn("hidden", good_link)

    def test_multiple_failures_on_one_decision_share_first_place(self):
        replay = dict(
            case="p01.2",
            policy="act-025",
            directives={
                rule: dict(broken_s=t)
                for rule, t in (
                    ("look", None),
                    ("dura", 3.3),
                    ("draw", 3.3),
                    ("release", 8.0),
                )
            },
        )
        mark = lesson_review.link("practice-2", replay)
        self.assertEqual(mark["first"], ["draw", "dura"])
        self.assertEqual(mark["time_s"], 3.3)
        self.assertIn("set=practice-2", mark["path"])
