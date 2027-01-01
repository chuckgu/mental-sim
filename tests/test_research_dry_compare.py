"""Recount the public pairs. No simulator or device is initialised here."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import re
import unittest

from drillbench.studio import dry
from scripts.research import dry_compare as study
from scripts.research import dry_policy
from scripts.research.laminotomy_study import DRY


def result(name, **more):
    return (
        dict(
            verdict=name,
            success=name == "completed",
            harm=False,
            opened_mm2=8.0,
            missed_bleed=False,
        )
        | more
    )


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public = json.loads(study.PUBLIC.read_text())
        cls.cases = study.cases(cls.public)

    def test_cases_and_limits_match_before_ignoring_the_lesion(self):
        for key, case in self.cases.items():
            self.assertEqual(case.lesion, DRY)
            facts = json.loads(json.dumps(asdict(case)))
            facts.pop("lesion")
            actual = dict(self.public["cases"][key])
            actual.pop("lesion")
            self.assertEqual(facts, actual)
        changed = json.loads(json.dumps(self.public))
        changed["cases"]["c01.4"]["period_s"] += 0.01
        with self.assertRaises(ValueError):
            study.cases(changed)
        changed = json.loads(json.dumps(self.public))
        changed["profile"]["limits"]["open"] -= 0.05
        with self.assertRaises(ValueError):
            study.cases(changed)

    def test_pairing_by_patient_and_policy_never_substitutes_oracle(self):
        blank = {
            (key, name): result("completed")
            for name in dry_policy.POLICIES
            for key in self.cases
        }
        normal = study.pair(self.public, blank)
        moved = dict(self.public, episodes=list(reversed(self.public["episodes"])))
        self.assertEqual(study.pair(moved, blank), normal)
        missing = [r for r in normal if r["same"] is None]
        self.assertEqual(len(missing), 18)
        self.assertTrue(
            all(r["policy"] == "feel_twice" and r["full"] is None for r in missing)
        )
        ineligible = dict(
            self.public,
            episodes=[r for r in self.public["episodes"] if r["policy"] != "force"],
        )
        with self.assertRaises(ValueError):
            study.pair(ineligible, blank)
        twice = dict(self.public, episodes=self.public["episodes"] * 2)
        with self.assertRaises(ValueError):
            study.pair(twice, blank)

    def test_same_verdict_can_hide_a_missed_bleed(self):
        a = result("completed", success=False, harm=True, missed_bleed=True)
        b = result("completed")
        self.assertNotEqual(study.outcome(a), study.outcome(b))
        self.assertEqual(study.differences(a, b), ["missed_bleed"])
        self.assertIn(
            "suction_collision",
            study.differences(result("tool_collision", harm=True), b),
        )
        self.assertEqual(study.differences(None, b), ["unpaired"])
        with self.assertRaises(ValueError):
            study.outcome(dict(b, harm=True))

    def test_published_summary_by_patient(self):
        saved = json.loads(study.PUBLIC.with_name("dry-comparison.json").read_text())
        self.assertEqual(saved["task"], dry.TASK)
        self.assertEqual(saved["reference"], self.public["task"])
        self.assertEqual(
            saved["reference_sha256"], sha256(study.PUBLIC.read_bytes()).hexdigest()
        )
        self.assertEqual(saved["limits"], self.public["profile"]["limits"])
        self.assertEqual(saved["order"], ["success", "harm", "other"])
        rows = saved["episodes"]
        self.assertEqual(len(rows), 18 * 7)
        self.assertEqual(len({(p["case"], p["policy"]) for p in rows}), len(rows))
        full = {(p["case"], p["policy"]): p for p in self.public["episodes"]}

        def grade(x):
            return 0 if x["success"] else 1 if x["harm"] else 2

        for name in dry_policy.POLICIES:
            group = [p for p in rows if p["policy"] == name]
            self.assertEqual({p["case"] for p in group}, set(self.cases))
            n = equal = 0
            counts = Counter()
            for p in group:
                report = p["dry"]
                self.assertEqual(report["task"], dry.TASK)
                self.assertNotIn("bleeding", report["report"] or {})
                counts["dry", grade(report)] += 1
                original = full.get((p["case"], name))
                if original is None:
                    self.assertIsNone(p["full"])
                    self.assertIsNone(p["same"])
                    continue
                self.assertEqual(p["full"], {k: original[k] for k in study.FIELDS})
                self.assertEqual(p["same"], grade(original) == grade(report))
                different = not p["same"] or original["verdict"] != report["verdict"]
                self.assertEqual(bool(p["differences"]), different)
                self.assertEqual("reference_dry" in p, different)
                if different:
                    self.assertEqual(p["reference_dry"]["task"], dry.TASK)
                    for field in (
                        "verdict",
                        "success",
                        "harm",
                        "report",
                        "time_s",
                        "opened_mm2",
                    ):
                        self.assertEqual(p["reference_dry"][field], report[field])
                    self.assertEqual(
                        p["differences"], study.differences(original, report)
                    )
                n += 1
                equal += grade(original) == grade(report)
                counts["full", grade(original)] += 1
            self.assertEqual(
                saved["counts"][name],
                dict(
                    dry=[counts["dry", i] for i in range(3)],
                    full=[counts["full", i] for i in range(3)] if n else None,
                    paired=n,
                    same=equal if n else None,
                ),
            )
        self.assertEqual(sum(x["paired"] for x in saved["counts"].values()), 108)
        self.assertEqual(study.summary(rows), saved["counts"])

    def test_both_practice_guides_match_the_published_trials(self):
        root = study.ROOT
        suite = json.loads(study.PUBLIC.with_name("dry-comparison.json").read_text())
        rows = suite["episodes"]
        valid = [p for p in rows if p["same"] is not None]
        different = [p for p in rows if "reference_dry" in p]
        trials = json.loads(study.PUBLIC.with_name("dry-mechanics.json").read_text())

        def counts(values):
            return " / ".join(map(str, values)) if values else "—"

        table = []
        for policy, line in study.summary(rows).items():
            cases = [
                p["case"][1:3]
                for p in rows
                if p["policy"] == policy and p["same"] is False
            ]
            table.append(
                [
                    policy,
                    counts(line["dry"]),
                    counts(line["full"]),
                    f"{line['same']}/{line['paired']}" if line["paired"] else "—",
                    ", ".join(cases) or "—",
                ]
            )
        commands = [
            "./studio setup --dependencies-only",
            "./studio dry --case p01.4",
            "python3 examples/research/dry.py --case p05.4",
        ]
        for language, name in (("", "README.ko.md"), ("en/", "README.md")):
            folder = root / "docs/product/research" / language
            src = (folder / "DRY.md").read_text()
            self.assertIn(
                f"(docs/product/research/{language}DRY.md)", (root / name).read_text()
            )
            for url in re.findall(r"\]\(([^)]+)\)", src):
                if "://" not in url:
                    self.assertTrue((folder / url.split("#")[0]).exists(), url)
            self.assertEqual(
                src.split("```sh\n", 1)[1].split("\n```", 1)[0].splitlines(), commands
            )
            text = src.split("\n## ", 1)[1]
            data = [
                [c.strip(" `") for c in r.strip("|").split("|")]
                for r in text.split("\n## ", 1)[0].splitlines()
                if r.startswith("|")
            ]
            self.assertEqual(data[2:], table)
            for value in (
                sum(p["same"] for p in valid),
                len(valid),
                len(different),
                f"{sum(r['samples'] for r in trials):,}",
                f"{max(r['force_max_n'] for r in trials) * 1000:.0f} mN",
                f"{max(r['removed_mm3'] for r in trials):.6f} mm³",
                f"{max(r['peak_depth_mm'] for r in trials):.5f} mm",
            ):
                self.assertIn(str(value), text)

    def test_dry_timings_separate_startup_and_cache_on_each_core(self):
        from statistics import median

        root = study.ROOT
        saved = json.loads((root / "benchmarks/dry-timing.json").read_text())
        self.assertEqual(saved["sample"], "p05.4")
        self.assertEqual(saved["threads"], 1)
        self.assertEqual(saved["arch"], "aarch64")
        self.assertEqual(len(saved["cores"]), 2)
        self.assertEqual(len({r["max_kHz"] for r in saved["cores"]}), 2)
        for cpu in saved["cores"]:
            times = cpu["repetitions"]
            self.assertRegex(cpu["native"], r"^[0-9a-f]{64}$")
            self.assertEqual([x["cold"] for x in times], [True, False, False, False])
            for x in times:
                self.assertEqual(x["affinity"], [cpu["core"]])
                self.assertEqual(x["max_kHz"], cpu["max_kHz"])
                self.assertEqual(
                    (x["case"], x["policy"], x["simulated_s"]), ("p05.4", "force", 45)
                )
                self.assertAlmostEqual(x["import_s"] + x["setup_s"], x["start_s"])
            self.assertEqual(cpu["first_start_s"], times[0]["start_s"])
            for field in ("wall_s", "cpu_s", "start_s"):
                self.assertEqual(
                    cpu["cached_" + field], median(t[field] for t in times[1:])
                )
            for lang in ("", "en/"):
                text = (root / "docs/product/research" / lang / "DRY.md").read_text()
                for k in ("first_start_s", "cached_wall_s", "cached_start_s"):
                    self.assertIn(
                        f"{cpu[k]:.2f}",
                        next(
                            line
                            for line in text.splitlines()
                            if "dry-timing.json" in line
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
