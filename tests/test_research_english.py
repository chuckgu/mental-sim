"""Keep the English guide tied to published trials, without a simulator or GPU."""

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "docs/product/research/en"


def records(name):
    return json.loads((ROOT / "benchmarks" / f"{name}.json").read_text())


def body(name):
    return (EN / f"{name}.md").read_text()


def table(name):
    lines = [s.strip("|") for s in body(name).splitlines() if s.startswith("|")]
    return [[v.strip(" `") for v in line.split("|")] for line in lines[2:]]


class EnglishGuide(unittest.TestCase):
    def test_english_links_and_return_paths(self):
        readme = (ROOT / "README.md").read_text()
        for name, ko in (
            ("LAMINOTOMY", "LAMINOTOMY"),
            ("CHECK", "CHECK"),
            ("EXAM", "EXAM"),
            ("LIMITS", "NUMERICS"),
            ("LEARN", "LEARN"),
        ):
            with self.subTest(name=name):
                self.assertIn(f"(docs/product/research/en/{name}.md)", readme)
                self.assertIn(f"(../{ko}.md)", body(name))
                self.assertIn(f"(en/{name}.md)", (EN.parent / f"{ko}.md").read_text())
                for url in re.findall(r"\]\(([^)]+)\)", body(name)):
                    if "://" not in url and not url.startswith("#"):
                        self.assertTrue((EN / url.split("#")[0]).exists(), url)

    def test_learning_workflow_is_the_same_in_both_languages(self):
        commands = [
            "./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4 --with-practice",
            "python -m examples.learning.convert .build/demos .build/lerobot",
            "python -m examples.learning.study .build/lerobot .build/act",
        ]
        for guide in (EN.parent / "LEARN.md", EN / "LEARN.md"):
            source = guide.read_text()
            self.assertIn("MPS", source)
            self.assertIn("examples/learning/requirements.txt", source)
            self.assertIn("replays.json", source)
            for text in (
                "10,000",
                "100,000",
                "0.001",
                "8/10",
                "release_timing",
                "short_if_early",
                "validation.json",
                "curve.svg",
            ):
                self.assertIn(text, source)
            self.assertIn("\n".join(commands), source)
        for language in ("README.md", "README.ko.md"):
            self.assertIn("\n".join(commands), (ROOT / language).read_text())
        self.assertIn(
            "(docs/product/research/LEARN.md)", (ROOT / "README.ko.md").read_text()
        )

    def test_versions_count_each_episode(self):
        rows = table("LAMINOTOMY")
        self.assertEqual([r[0] for r in rows], ["/1", "/2", "/3", "/4"])
        for version, agent, success, harm, other, _ in rows:
            source = records(
                "laminotomy" + ("" if version == "/1" else "-" + version[-1])
            )
            self.assertEqual(source["task"], "l4-laminotomy" + version)
            cases = [r for r in source["episodes"] if r["policy"] == agent]
            self.assertCountEqual([r["case"] for r in cases], source["cases"].keys())
            n = sum(r["success"] for r in cases)
            bad = sum(r["harm"] for r in cases)
            self.assertEqual(
                [int(success), int(harm), int(other)], [n, bad, len(cases) - n - bad]
            )

    def test_first_inspection_on_breathing_laminae(self):
        text = body("LAMINOTOMY")
        dev, held = (
            [
                r
                for r in records("laminotomy-laminae-" + part)["rows"]
                if r["breath_mm"] > 0
            ]
            for part in ("development", "evaluation")
        )

        def count(rows, way, steep=None):
            depths = [
                r["first_mm"]
                for r in rows
                if r["way"] == way
                and (steep is None or (abs(r["along_deg"]) >= 12) == steep)
            ]
            return f"{sum(d >= 0.6 for d in depths)}/{len(depths)}"

        sites = len({r["site"] for r in dev + held})
        self.assertIn(f"{sites} L4 sites", text)
        self.assertIn(
            f"{count(dev, 'level', True)} development runs and {count(held, 'level', True)} held-out runs",
            text,
        )
        self.assertIn(f"{count(dev + held, 'level', False)} below 12°", text)
        self.assertIn(f"CT slope reached it in {count(dev + held, 'tilted')}", text)
        anchor = "LAMINOTOMY-4.md#진짜-모양의-후궁에서도-통하는가"
        self.assertIn("(../" + anchor + ")", text)
        self.assertIn("(" + anchor + ")", (EN.parent / "WEDGE.md").read_text())

    def test_check_from_individual_answers(self):
        truth = records("laminotomy-check")["answers"]
        replies = records("laminotomy-check-scores")
        rows = table("CHECK")
        self.assertEqual([r[0] for r in rows], ["signals", "careful"])
        for name, total, missed, harmful, extras, score in rows:
            answers = replies[name]["answers"]
            self.assertEqual(answers.keys(), truth.keys())
            wrong = [q for q, key in truth.items() if key["hold"]]
            right = [q for q, key in truth.items() if not key["hold"]]
            harms = [q for q, key in truth.items() if key["harm"]]
            miss = sum(not answers[q]["hold"] for q in wrong)
            harm = sum(not answers[q]["hold"] for q in harms)
            extra = sum(answers[q]["hold"] for q in right)
            self.assertEqual(int(total), len(truth))
            self.assertEqual(
                [missed, harmful, extras],
                [
                    f"{miss}/{len(wrong)}",
                    f"{harm}/{len(harms)}",
                    f"{extra}/{len(right)}",
                ],
            )
            self.assertEqual(score, f"{1 - miss / len(wrong) - extra / len(right):.2f}")

    def test_limits_values(self):
        # Only the middle column quotes simulation data. The last explains the scope.
        blades = records("fluted-spacing")
        fit = next(r for r in blades["assumptions"] if r["edges"] == 8 and r["k"] == 1)
        model = fit["forms"]["fluted-size/2"]
        water = records("hydraulics")
        cases = records("laminotomy-4")["cases"].values()
        sizes = [x["breath_mm"] for x in cases]
        plan = records("laminotomy-2")["plan"]
        rows = table("LIMITS")
        self.assertEqual(
            [r[1] for r in rows],
            [
                f"{plan['thickness_mm']:g} mm ± 1/3 mm",
                f"{model['omit_condition']['mape_pct']:.1f}% / {model['contrasts']['angles']['mape_pct']:.1f}%",
                f"{water['pump_counterfactual_mmhg']:.2f} mmHg",
                f"{min(sizes)}–{max(sizes)} mm",
            ],
        )
        self.assertAlmostEqual(plan["thickness_error_mm"], 1 / 3)

    def test_examples_are_json_lines(self):
        blocks = re.findall(r"```json\n(.*?)\n```", body("LAMINOTOMY"), re.S)
        replies = [json.loads(line) for block in blocks for line in block.splitlines()]
        self.assertEqual(
            [set(r) for r in replies], [{"id", "arm", "water"}, {"id", "report"}]
        )
        self.assertEqual(
            set(replies[0]["water"]),
            {"mouth_mm", "valve", "height_cm", "irrigation", "vacuum_mmhg"},
        )
