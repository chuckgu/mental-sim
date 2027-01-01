"""Check both comparisons on saved and synthetic outcomes, without a fluid run."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.research import dry_order as order, dry_transfer as transfer
from tests.test_research_dry_transfer import grade, trials, wet


def training(worst, best):
    rows = trials()
    for row in rows:
        if row["index"] == worst:
            row.update(grade(False, True))
        if row["index"] == best:
            row.update(grade(time=30.0))
    i, counts = transfer.choose(rows)
    return dict(
        task=transfer.dry.TASK,
        draw=transfer.demos.KEY,
        patients=transfer.N,
        patient_key=transfer.study.digest(
            {
                name: asdict(c)
                for name, c in transfer.dry_stream.patients(train=transfer.N)
            }
        ),
        settings=list(map(asdict, transfer.SETTINGS)),
        counts=counts,
        selected=i,
        episodes=rows,
        protocol_sha256=sha256(Path(transfer.__file__).read_bytes()).hexdigest(),
    )


class Order(unittest.TestCase):
    def test_public_draw_rebuilds_all_three_arms_before_full_practice(self):
        root = Path(__file__).resolve().parents[1]
        locked = json.loads((root / "benchmarks/dry-training.json").read_text())
        raw = {k: v for k, v in locked.items() if k != "comparison"}
        self.assertEqual(order.lock(raw), locked)
        idx = locked["comparison"]["indices"]
        self.assertEqual(len(set(idx.values())), 3)
        chosen = idx["selected"]
        last = idx["last"]
        data = {(r["case"], r["index"]): r for r in raw["episodes"]}
        cases = transfer.labels()
        self.assertEqual(len(data), 144)
        self.assertTrue(all(data[k, i]["success"] for k in cases for i in (chosen, 0)))
        self.assertEqual(
            median(data[k, 0]["time_s"] - data[k, chosen]["time_s"] for k in cases), 0.0
        )
        self.assertEqual(
            sum(data[k, last]["verdict"] == "tissue_contact" for k in cases), 4
        )
        for loc in ("", "en"):
            doc = (root / "docs/product/research" / loc / "DRY.md").read_text()
            self.assertIn("144", doc)
            for i in idx.values():
                self.assertIn(f"{raw['counts'][i]['success']}/{len(cases)}", doc)
                step = raw["settings"][i]["step_mm"]
                ratio = raw["settings"][i]["ratio"]
                self.assertIn(
                    f"{step:.2f} mm" + (", " if loc else "·") + f"{ratio:.2f}", doc
                )

    def test_full_practice_replays_the_declared_comparisons(self):
        root = Path(__file__).resolve().parents[1]
        folder = root / "benchmarks"
        locked = json.loads((folder / "dry-training.json").read_text())
        report = json.loads((folder / "dry-practice.json").read_text())
        self.assertEqual(report["comparison"], locked["comparison"])
        self.assertEqual(report["task"], order.four.TASK)
        rows = report["episodes"]
        self.assertEqual(
            [r["case"] for r in rows], [f"p{i:02d}.4" for i in range(1, 11)]
        )
        names = set(locked["comparison"]["indices"])
        self.assertEqual(report["runs"], len(rows) * len(names))
        for row in rows:
            self.assertEqual(set(row), {"case", *names})
            for name in names:
                self.assertEqual(set(row[name]), {*transfer.RESULTS, "directives"})
        self.assertEqual(order.contrast(rows), report["result"])
        for name in ("selected", "last"):
            joint = [r for r in rows if r[name]["success"] and r["original"]["success"]]
            delta = [r["original"]["time_s"] - r[name]["time_s"] for r in joint]
            compared = report["result"][name]
            self.assertEqual(compared["joint"], len(delta))
            self.assertEqual(
                compared["median_saved_s"], round(median(delta), 6) if delta else None
            )
        comparison = report["result"]
        self.assertEqual(comparison["selected"]["median_saved_s"], 0)
        self.assertFalse(comparison["selected"]["improved"])
        self.assertTrue(comparison["last_worse"])
        self.assertEqual(comparison["decided_by"], "harm")
        self.assertEqual(comparison["last"]["different"], ["p06.4"])
        self.assertEqual(
            [r["case"] for r in rows if r["last"]["verdict"] == "tissue_contact"],
            ["p06.4"],
        )
        self.assertEqual(
            sorted(
                round(r["original"]["time_s"] - r["selected"]["time_s"], 1)
                for r in rows
            ),
            [-2.8, *([0.0] * 7), 9.2, 18.0],
        )
        # The order of results printed in either language follows the protocol.
        rates = []
        for name in ("original", "selected", "last"):
            good = sum(r[name]["success"] for r in rows)
            harms = sum(r[name]["harm"] for r in rows)
            rates.append(f"{good}/{harms}/{len(rows) - good - harms}")
        for loc in ("", "en"):
            doc = (root / "docs/product/research" / loc / "DRY.md").read_text()
            para = next(
                line for line in doc.splitlines() if "dry-practice.json" in line
            )
            self.assertIn(" · ".join(rates), para)

    def test_use_the_last_distinct_setting(self):
        for last, best, expected in ((3, 0, 3), (5, 2, 5), (0, 1, 5)):
            self.assertEqual(
                order.arms(training(last, best)),
                dict(original=0, selected=best, last=expected),
            )

    def test_compare_identical_best_contrast_and_require_identical_grades_for_time(
        self,
    ):
        rows = wet()
        best = transfer.compare(rows)
        for row in rows:
            row["last"] = grade(time=43.0)
        result = order.contrast(rows)
        self.assertEqual(result["selected"], best)
        self.assertTrue(result["last_worse"])
        self.assertEqual(result["decided_by"], "time")
        for row in rows:
            row["last"] = grade(time=42.9)
        self.assertIsNone(order.contrast(rows)["last_worse"])
        for row in rows:
            row["last"] = grade(time=40.0)
        self.assertFalse(order.contrast(rows)["last_worse"])
        rows[0]["original"] = rows[2]["last"] = grade(False)
        self.assertEqual(order.contrast(rows)["decided_by"], "changed_grades")
        rows[1]["last"] = grade(False)
        self.assertTrue(order.contrast(rows)["last_worse"])
        self.assertEqual(order.contrast(rows)["decided_by"], "success")
        rows[0]["original"] = grade(False, True)
        self.assertFalse(order.contrast(rows)["last_worse"])
        self.assertEqual(order.contrast(rows)["decided_by"], "harm")
        for row in rows:
            row["original"] = row["last"] = grade(False)
        self.assertIsNone(order.contrast(rows)["last_worse"])

    def test_freeze_before_practice_and_reject_changed_inputs(self):
        plan = order.lock(training(2, 1))
        with patch.object(
            order.study, "profile", side_effect=AssertionError("touched a device")
        ):
            with self.assertRaises(ValueError):
                order.practice({}, None, 1)
            plan["comparison"]["indices"]["last"] = 4
            with self.assertRaises(ValueError):
                order.practice(plan, None, 1)

    def test_each_setting_once_and_integrity_on_resume(self):
        for i in (0, 3):
            plan = order.lock(training(1, i))
            index = plan["comparison"]["indices"]
            seen = []

            def courses(case, group):
                seen.append(case)
                self.assertEqual(len(group), 3 if i else 2)
                for name, maker in group.items():
                    act = maker(case)
                    expected = transfer.SETTINGS[index[name]]
                    self.assertAlmostEqual(act.inner.limits.open, expected.ratio)
                    self.assertAlmostEqual(
                        getattr(act.inner, "step_mm", 0.3), expected.step_mm
                    )
                    summary = dict(
                        **grade(),
                        verdict="completed",
                        opened_mm2=10.0,
                        report=None,
                        directives={},
                    )
                    yield {name: dict(summary=summary)}, []

            with (
                TemporaryDirectory() as root,
                patch.object(order.study, "profile", return_value={"code": "test"}),
                patch.object(order.study, "courses", courses),
            ):
                result = order.practice(plan, Path(root), 1)
                self.assertEqual(result["runs"], 30 if i else 20)
                self.assertEqual(order.practice(plan, Path(root), 1), result)
                self.assertEqual(
                    seen, [c for _, c in transfer.outside.practice(order.four.TASK)]
                )
                path = Path(root) / "p01.4.json"
                saved = json.loads(path.read_text())
                saved["row"]["last"]["time_s"] = 100.0
                path.write_text(json.dumps(saved))
                with self.assertRaises(ValueError):
                    order.practice(plan, Path(root), 1)


if __name__ == "__main__":
    unittest.main()
