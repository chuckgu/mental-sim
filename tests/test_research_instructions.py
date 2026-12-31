"""The page of instructions says what the published trials say."""

import json
from pathlib import Path
import re
import unittest

from scripts.research.laminotomy_exam import luck

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/product/research/INSTRUCTIONS.md"
# In the order of the rows: version, keeps every instruction, leaves this one out.
CHANGED = (
    (2, "careful", "no_touch"),
    (2, "careful", "no_look"),
    (2, "careful", "no_draw"),
    (2, "careful", "no_dura"),
    (2, "careful", "no_release"),
    (3, "careful", "no_release"),
    (4, "follow", "still"),
    (4, "follow", "go_on"),
)
OPEN = (
    (2, "careful", "no_clear"),
    (3, "careful", "no_need"),
    (3, "careful", "no_wash"),
    (4, "follow", "stay"),
)


def rows(heading):
    part = PAGE.read_text().split(f"## {heading}\n")[1].split("\n## ")[0]
    lines = [x for x in part.splitlines() if x.startswith("|")][2:]
    return [x.strip("|").split("|") for x in lines]


def scores(version, policy):
    path = ROOT / f"benchmarks/laminotomy-{version}.json"
    trials = sorted(json.loads(path.read_text())["episodes"], key=lambda e: e["case"])
    return [e["success"] - e["harm"] for e in trials if e["policy"] == policy]


class Page(unittest.TestCase):
    def check(self, cell, version, whole, without):
        """Patients and how many of them fared otherwise, as the cell tells them."""
        a, b = scores(version, whole), scores(version, without)
        told = re.search(r"(\d+)명 중 (\d+)명", cell)
        apart = sum(x != y for x, y in zip(a, b, strict=True))
        self.assertEqual((len(a), apart), tuple(map(int, told.groups())))
        return luck(a, b)

    def test_instructions_that_changed_the_outcome(self):
        table = rows("결과를 바꾼 지시")
        self.assertEqual(len(table), len(CHANGED))
        for row, trial in zip(table, CHANGED):
            with self.subTest(row[0]):
                p = self.check(row[3], *trial)
                self.assertEqual(float(row[4]), round(p, len(row[4].split(".")[1])))
        self.assertIn("다섯만 성공했다", PAGE.read_text().replace("\n", " "))
        self.assertEqual(scores(4, "still").count(1), 5)

    def test_instructions_whose_worth_is_open(self):
        table = rows("값어치를 알 수 없는 지시")
        self.assertEqual(len(table), len(OPEN))
        for row, trial in zip(table, OPEN):
            with self.subTest(row[0]):
                self.assertEqual(self.check(row[1], *trial), 1.0)

    def test_links(self):
        for link in re.findall(r"\]\(([^)#]+)", PAGE.read_text()):
            self.assertTrue((PAGE.parent / link).exists(), link)


if __name__ == "__main__":
    unittest.main()
