"""Keep the English guide tied to published trials, without a simulator or GPU."""

from itertools import product
import json
from pathlib import Path
import re
from statistics import median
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


def tables(name):
    return [
        [
            [v.strip(" `") for v in row.strip("|").split("|")]
            for row in block.splitlines()[2:]
        ]
        for block in body(name).split("\n\n")
        if block.startswith("|")
    ]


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
            ("TILT", "TILT"),
            ("REGISTRATION", "REGISTRATION"),
            ("INSTRUCTIONS", "INSTRUCTIONS"),
            ("FACE_MODEL", "FACE_MODEL"),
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
                "20,000",
                "40,000",
                "5%",
                "FP32",
                "--through pilot",
                "pilot.json",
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

    def test_instruction_comparisons_use_pairs_and_the_size_of_the_grade_change(self):
        changed, uncertain, _ = tables("INSTRUCTIONS")
        pairs = (
            ("laminotomy-2", "careful", "no_touch no_look no_draw no_dura no_release"),
            ("laminotomy-3", "careful", "no_release"),
            ("laminotomy-4", "follow", "still"),
            ("round-1", "follow", "go_on"),
            ("flavectomy-2-again", "touch", "no_level no_feel"),
            ("flavectomy", "careful", "no_stop"),
            ("flavectomy", "plan", "press"),
            ("laminotomy-2", "careful", "no_clear"),
            ("laminotomy-3", "careful", "no_need no_wash"),
            ("round-1", "follow", "stay"),
            ("round-1", "feel_out", "feel"),
            ("flavectomy-2-again", "touch", "no_nibble"),
        )
        entries = iter(changed + uncertain)
        for source, baseline, omissions in pairs:
            scores = {}
            for e in records(source)["episodes"]:
                scores.setdefault(e["policy"], {})[e["case"]] = int(e["success"]) - int(
                    e["harm"]
                )
            for policy in omissions.split():
                a, b = scores[baseline], scores[policy]
                self.assertEqual(a.keys(), b.keys())
                delta = [a[k] - b[k] for k in a if a[k] != b[k]]
                line = next(entries)
                self.assertEqual(line[2], f"{len(delta)}/{len(a)}")
                if not delta:
                    continue
                far = sum(
                    abs(sum(changes)) >= abs(sum(delta))
                    for changes in product(*[(v, -v) for v in delta])
                )
                p = far / 2 ** len(delta)
                number = (
                    line[4]
                    if len(line) == 5
                    else re.search(r"p = ([0-9.]+)\)", line[3])[1]
                )
                digits = 3 + (p < 1e-3) + (p < 1e-4)
                want = f"{p:.{digits}f}"
                if digits == 3:
                    want = want.rstrip("0").rstrip(".")
                self.assertEqual(number, want)
        self.assertIsNone(next(entries, None))

    def test_ligament_table_agrees_with_the_published_results(self):
        *_, rows = tables("FLAVECTOMY")
        data = records("flavectomy")
        order = "plan small press careful no_stop no_feel no_nibble both pressed"
        for (_, *shown), name in zip(rows, order.split(), strict=True):
            c, d = data["policies"][name], data["changes"].get(name)
            want = [str(c["success"]), str(c["harm"]), f"{c['time_s']:.0f} s"]
            want += [str(d[k]) for k in ("worse", "better")] if d else ["–", "–"]
            want += [f"{d['p']:.3f}"] if d else ["–"]
            self.assertEqual(shown[:3] + shown[4:], want, name)

    def test_tilt_table_agrees_with_each_site_phase_and_reading(self):
        errors, views, soft = tables("TILT")
        levels = records("laminotomy-levels")["rows"]
        old = records("laminotomy-laminae-off")["rows"]

        def reached(rows):
            return f"{sum(r['first_mm'] >= 0.6 for r in rows)}/{len(rows)}"

        def peak(rows):
            return f"{max(r['first_mm'] for r in rows):.2f}"

        def duration(rows):
            return f"{median(r['time_s'] for r in rows if 'time_s' in r):.0f}"

        self.assertEqual(len(errors), 8)
        for angle, depth, policy, *values in errors:
            off = int(angle[:-1].replace("−", "-")), float(depth[:-3].replace("−", "-"))
            a, b = [
                [
                    r
                    for r in raw
                    if (r.get("off_deg"), r.get("off_mm")) == off and r["way"] == policy
                ]
                for raw in (old, levels)
            ]
            self.assertEqual(
                values,
                [
                    reached(a),
                    reached(b),
                    peak(b),
                    f"{min(r['opened_mm2'] for r in a + b):.1f}",
                    duration(a + b),
                ],
            )

        def views_l4(split):
            by_force = records("laminotomy-laminae-" + split)["rows"]
            by_eye = records("laminotomy-sight-" + split)["rows"]
            return [
                r
                for r in by_force
                if r["way"] in ("level", "tilted") and r["breath_mm"] in (1.1, 1.5)
            ] + [r for r in by_eye if r["see_mm2"] == 0.1]

        development = views_l4("development")
        unseen = views_l4("evaluation") + [r for r in levels if "off_deg" not in r]

        def how(r):
            if r["way"] != "peek":
                return r["way"]
            return (
                "near" if (r["lens"] == "head") == (r["along_deg"] > 0) else "opposite"
            )

        methods = ("level", "watch", "opposite", "near", "tilted")
        for (steep, method), row in zip(
            product((True, False), methods), views, strict=True
        ):
            first, second = [
                [
                    r
                    for r in group
                    if (abs(r["along_deg"]) >= 12) == steep and how(r) == method
                ]
                for group in (development, unseen)
            ]
            self.assertEqual(row[0], "≥12°" if steep else "<12°")
            self.assertEqual(
                row[2:],
                [
                    reached(first),
                    reached(second),
                    peak(second),
                    duration(first + second),
                ],
            )

        sites = {r["site"] for r in development}
        gentle = records("laminotomy-gentle")["rows"]
        for way, row in zip(
            ("wary", "slow", "fine", "both", "look"), soft, strict=True
        ):
            rows = [r for r in gentle if r["site"] in sites and r["way"] == way]
            late = sum("failed" in r for r in rows)
            self.assertEqual(
                row[3:],
                [reached(rows), peak(rows), f"{late}/{len(rows)}", duration(rows)],
            )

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
        from scripts.research.flavectomy_study import BAND

        blades = records("fluted-spacing")
        fit = next(r for r in blades["assumptions"] if r["edges"] == 8 and r["k"] == 1)
        model = fit["forms"]["fluted-size/2"]
        water = records("hydraulics")
        cases = records("laminotomy-4")["cases"].values()
        sizes = [x["breath_mm"] for x in cases]
        low, high = BAND["stiff"]
        plan = records("laminotomy-2")["plan"]
        rows = table("LIMITS")
        self.assertEqual(
            [r[1] for r in rows],
            [
                f"{plan['thickness_mm']:g} mm ± 1/3 mm",
                f"{model['omit_condition']['mape_pct']:.1f}% / {model['contrasts']['angles']['mape_pct']:.1f}%",
                f"{water['pump_counterfactual_mmhg']:.2f} mmHg",
                f"{low:g}–{high:g} N/mm",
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
