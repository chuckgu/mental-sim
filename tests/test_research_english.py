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
            ("ORDERS", "ORDERS"),
            ("INLET", "INLET"),
        ):
            with self.subTest(name=name):
                self.assertIn(f"(docs/product/research/en/{name}.md)", readme)
                self.assertIn(f"(../{ko}.md)", body(name))
                self.assertIn(f"(en/{name}.md)", (EN.parent / f"{ko}.md").read_text())
                for url in re.findall(r"\]\(([^)]+)\)", body(name)):
                    if "://" not in url and not url.startswith("#"):
                        self.assertTrue((EN / url.split("#")[0]).exists(), url)

    def test_inlet_table_uses_the_eight_timing_offsets_and_distinguishes_the_fine_grid(
        self,
    ):
        from statistics import mean, stdev

        raw = records("inlet")
        positions = {
            "none": "Off",
            "portal": "Portal",
            "beside": "Beside",
            "inside": "Beside then inside",
        }
        entries = {"side": "Side wall", "lens": "Lens"}

        def cell(key, runs, decimals=1):
            scale = 1 if key == "clear_after_s" else 100
            values = [r[key] * scale for r in runs if r[key] is not None]
            if not values:
                return "—"
            self.assertEqual(len(values), 8)
            return f"{mean(values):.{decimals}f}±{stdev(values):.{decimals}f}"

        expected = []
        for r in raw["conditions"]:
            runs = r["runs"]
            expected.append(
                [
                    entries[r["inlet"]],
                    positions[r["suction"]],
                    *[
                        cell(k, runs)
                        for k in ("view_cutting", "clear_after_s", "floor_end")
                    ],
                    *[cell(k, runs, 0) for k in ("aspirated", "exited", "left")],
                ]
            )
        self.assertEqual(table("INLET"), expected)
        fine = {
            (r["inlet"], r["suction"]): r["runs"][0]
            for r in records("inlet-fine")["conditions"]
        }
        side = fine["side", "beside"]
        self.assertIsNone(side["clear_after_s"])
        self.assertIn(f"{100 * side['floor_end']:.1f}%", body("INLET"))
        self.assertIn(f"{fine['lens', 'beside']['clear_after_s']:.1f} s", body("INLET"))

    def test_order_client_examples_and_published_practice_runs(self):
        en = body("ORDERS")
        ko = (EN.parent / "ORDERS.md").read_text()
        names = re.findall(r"^\|`(\w+)`", en, re.M)
        self.assertEqual(names, re.findall(r"^\|`(\w+)`", ko, re.M))
        self.assertEqual(len(set(names)), 9)
        source = [r.split("|") for r in ko.splitlines() if re.match(r"^\|\d판\|p", r)]
        rows = [r.split("|") for r in en.splitlines() if r.startswith("|p")]
        self.assertEqual(len(rows), 7)
        self.assertEqual(
            [(r[1], r[-5:]) for r in rows], [(r[2], r[-5:]) for r in source]
        )
        self.assertIn("return Model(hello, args.told)", en)
        self.assertIn("--orders", body("EXAM"))
        for example in re.findall(r"`(\{\"order\":.*?\})`", en):
            self.assertIn(json.loads(example)["order"], names)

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
