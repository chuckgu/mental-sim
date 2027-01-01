"""Recount each person in the public practice comparison, without running the arm."""

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from statistics import mean
import unittest

from drillbench.studio import dry_lamina as ct, dry_stream as wire
from scripts.research import dry_lamina_study as study

ROOT = ct.ROOT
BENCH = ROOT / "benchmarks"
LOCK = BENCH / "dry-lamina-choice.json"


def read(split):
    return json.loads((BENCH / f"dry-lamina-{split}.json").read_text())


class Counts(unittest.TestCase):
    def verify(self, split, data):
        lock = json.loads(LOCK.read_text())
        self.assertEqual(data["code"], lock["code"])
        self.assertEqual(data["source"], ct.SOURCE)
        self.assertEqual(data["license"], "CC BY-SA 4.0")
        self.assertEqual(data["split"], split)
        self.assertEqual(data["format"], lock["format"])
        choices = study.rules(split, None if split == "development" else lock["choice"])
        self.assertEqual({n: tuple(rs) for n, rs in data["choices"].items()}, choices)
        rows = data["rows"]
        self.assertEqual(study.summary(rows, split, choices), data["summary"])
        cases = {k: v for k, v in wire.patients(labels=["p01.4", "p02.4"])}
        self.assertEqual([c.support_n_mm for c in cases.values()], [7.0, 4.0])
        known = {}
        for r in data["readings"]:
            label = (r["lamina"], r["case"])
            self.assertNotIn(label, known)
            known[label] = r
            for key, limit in [
                ("thickness_mm", 0.5),
                ("across_deg", 5.0),
                ("along_deg", 5.0),
            ]:
                self.assertLessEqual(abs(r["ct"][key] - r["actual"][key]), limit)
        self.assertEqual(len(known), 2 * study.SITES[split])
        groups = defaultdict(list)
        views = {}
        for r in rows:
            name = r["lamina"], r["case"]
            self.assertIn(name, known)
            self.assertGreaterEqual(r["max_seen_mm2"], 0.0)
            self.assertEqual(r["max_seen_mm2"] > 0.2, r["first_seen_s"] is not None)
            if r["first_open_s"] is not None:
                self.assertGreaterEqual(r["opened_mm2"], 8.0)
                self.assertLessEqual(r["first_open_s"], r["time_s"])
            self.assertLessEqual(r["time_s"], 120.000001)
            self.assertEqual(r["harm"], r["end"] in ("tissue_contact", "side_contact"))
            if r["success"]:
                tissue = cases[r["case"]].below
                self.assertEqual(r["report"]["tissue"], tissue)
                if tissue == "ligament":
                    self.assertGreaterEqual(r["opened_mm2"], 8.0)
            eye = r["lens"]
            for move in r["lens_moves"]:
                self.assertEqual(r["rule"], "opposite")
                self.assertNotEqual(eye, move["destination"])
                self.assertAlmostEqual(
                    move["end_s"] - move["start_s"],
                    min(10, 120.0 - move["start_s"]),
                    delta=1e-5,
                )
                if move["end_s"] - move["start_s"] > 9.999:
                    eye = move["destination"]
            self.assertEqual(r["final_lens"], eye)
            # The four rules diverge only when widening a ligament window.
            # In particular they must take exactly the same path on dura.
            view = (r["lamina"], r["case"], r["policy"], r["lens"])
            first = views.setdefault(view, r)
            self.assertEqual(first["first_seen_s"], r["first_seen_s"])
            if cases[r["case"]].below == "dura":
                self.assertEqual(first, {**r, "rule": first["rule"]})
            groups[r["policy"], r["rule"], r["lamina"][:3]].append(r)
        for outcome in data["summary"]:
            per = outcome["by_ct"]
            self.assertEqual(len(per), study.SITES[split] // 2)
            for person, score in per.items():
                pair = groups[outcome["policy"], outcome["rule"], person]
                self.assertEqual(len(pair), 8 if outcome["policy"] in choices else 4)
                self.assertEqual(score["n"], len(pair))
                for field in ("success", "harm"):
                    self.assertEqual(score[field], sum(r[field] for r in pair))
                self.assertAlmostEqual(score["mean_s"], mean(r["time_s"] for r in pair))
        for policy in choices:
            signs = Counter()
            for person in per:

                def harms(rule):
                    return sum(r["harm"] for r in groups[policy, rule, person])

                a, b = harms("estimate"), harms("visible")
                signs["less" if a < b else "more" if a > b else "equal"] += 1
            self.assertEqual(
                data["estimate_vs_visible"][policy],
                {k: signs[k] for k in ("less", "equal", "more")},
            )
        return known

    def test_development_choice_uses_all_four_rules_and_both_sides(self):
        data = read("development")
        readings = self.verify("development", data)
        self.assertEqual(len(data["rows"]), 504)
        for patient, spec in study.specimens("development"):
            self.assertEqual(readings[patient]["ct"], asdict(spec.reading))
            self.assertEqual(
                readings[patient]["actual"], asdict(ct.Reading.exact(spec.place))
            )
        fixed = json.loads(LOCK.read_text())
        self.assertEqual(data["key"], fixed["development"])
        self.assertEqual(fixed["choice"], study.select(data["rows"]))
        self.assertEqual(set(fixed["choice"]), {"wary", "peek"})

    def test_cli_uses_the_development_choice_unless_an_area_rule_is_supplied(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from drillbench.studio import cli

        parser = cli.parser()
        choices = json.loads(LOCK.read_text())["choice"]
        for motion in ("wary", "peek"):
            base = [
                "dry",
                "--case",
                "p01.4",
                "--lamina",
                "034-L4-L",
                "--policy",
                motion,
            ]
            different = next(x for x in study.dry_opening.RULES if x != choices[motion])
            for flags, expected in [
                ([], choices[motion]),
                (["--area", different], different),
            ]:
                out = StringIO()
                with patch.object(ct, "Lamina") as cut, redirect_stdout(out):
                    cut.return_value.done = True
                    cut.return_value.position = "tail"
                    cut.return_value.result.return_value = {}
                    wire.run(parser.parse_args(base + flags))
                self.assertEqual(json.loads(out.getvalue())["area_rule"], expected)

    def test_two_stiffness_ranges_are_not_interchangeable(self):
        public = json.loads((BENCH / "laminotomy-4.json").read_text())
        self.assertEqual(
            {p["support_n_mm"] for p in public["cases"].values()}, {9.27, 5.0}
        )
        cases = dict(wire.patients(labels=list(study.CASES)))
        self.assertEqual(
            {label: case.support_n_mm for label, case in cases.items()},
            {"p01.4": 7.0, "p02.4": 4.0},
        )

    def test_obscured_opening_in_the_example_is_verified_before_contact(self):
        attempts = {
            r["rule"]: r
            for r in read("development")["rows"]
            if (r["lamina"], r["case"], r["policy"], r["lens"])
            == ("034-L4-L", "p01.4", "wary", "tail")
        }
        visible = attempts["visible"]
        self.assertTrue(visible["harm"])
        self.assertLess(visible["max_seen_mm2"], 8)
        self.assertLess(visible["first_open_s"], visible["time_s"])
        for name in ("once", "estimate"):
            self.assertTrue(attempts[name]["success"])
            self.assertEqual(attempts[name]["first_open_s"], visible["first_open_s"])
            self.assertEqual(attempts[name]["time_s"], attempts["once"]["time_s"])
        for lang in ("", "en/"):
            doc = (ROOT / "docs/product/research" / lang / "DRY.md").read_text()
            for value in (
                f"{visible['first_open_s']:.1f}",
                f"{visible['time_s']:.1f}",
                f"{visible['max_seen_mm2']:.2f} mm²",
                f"{attempts['once']['time_s']:.1f}",
            ):
                self.assertIn(value, doc)

    def test_no_extra_test_ct_or_post_hoc_rule_in_the_held_out_table(self):
        fixed = json.loads(LOCK.read_text())
        val = read("evaluation")
        records = self.verify("evaluation", val)
        development = {r["lamina"][:3] for r in read("development")["readings"]}
        held = {site[:3] for site, _ in records}
        self.assertEqual(held, {"111", "113", "122", "254"})
        self.assertFalse(held & development)
        for p, rule in fixed["choice"].items():
            self.assertEqual(set(val["choices"][p]), {"visible", "estimate", rule})

    def test_documented_selection_and_outcomes_in_both_languages(self):
        chosen = json.loads(LOCK.read_text())["choice"]

        def cell(r):
            p, q = r["success"], r["harm"]
            return f"{100 * p:.1f} / {100 * q:.1f} / {100 * max(0, 1 - p - q):.1f} · {r['mean_s']:.1f} s"

        totals = []
        for split in ("development", "evaluation"):
            totals.append(
                {(r["policy"], r["rule"]): cell(r) for r in read(split)["summary"]}
            )
        dev, held = totals
        expected = [[p, r or "—", dev[p, r], held.get((p, r), "—")] for p, r in dev]
        for lang in ("", "en/"):
            text = (ROOT / "docs/product/research" / lang / "DRY.md").read_text()
            section = text.split("\n## ")[-1]
            rows = [
                [v.strip(" `") for v in line.strip("|").split("|")]
                for line in section.splitlines()
                if line.startswith("|")
            ]
            self.assertEqual(rows[2:], expected)
            for name, rule in chosen.items():
                self.assertIn(f"`{name}` → `{rule}`", section)
            for number in (7, 4, 9.27, 5):
                self.assertIn(f"{number} N/mm", section)
            self.assertIn("CC BY-SA 4.0", section)
            self.assertIn("https://doi.org/10.1038/s41597-021-01060-0", section)

    def test_contacts_and_early_stops_are_counted_separately_for_each_view(self):
        val = read("evaluation")
        for name in ("wary", "peek"):
            self.assertEqual(
                val["estimate_vs_visible"][name], dict(less=4, equal=0, more=0)
            )
        focus = [
            r for r in val["rows"] if (r["policy"], r["rule"]) == ("peek", "estimate")
        ]
        contacts = [r for r in focus if r["harm"]]
        self.assertEqual(Counter(r["lens"] for r in contacts), {"head": 5})
        unidentified = [r for r in contacts if r["first_seen_s"] is None]
        self.assertEqual(Counter(r["case"] for r in unidentified), {"p02.4": 4})
        [other] = [r for r in contacts if r["first_seen_s"] is not None]
        self.assertEqual((other["lamina"], other["case"]), ("122-L4-L", "p01.4"))
        self.assertLess(other["first_open_s"], other["first_seen_s"])
        self.assertAlmostEqual(other["max_seen_mm2"], 0.38, places=2)
        short = [r for r in focus if r["verdict"] == "incomplete"]
        self.assertEqual(Counter(r["lens"] for r in short), {"tail": 4})
        self.assertTrue(all(r["opened_mm2"] < 8 for r in short))
        for name in ("wary", "peek"):
            for rule in ("visible", "estimate"):
                attempts = [
                    r for r in val["rows"] if (r["policy"], r["rule"]) == (name, rule)
                ]
                self.assertEqual(len(attempts), 32)
                self.assertEqual(
                    sum(r["harm"] for r in attempts),
                    {
                        "wary": {"visible": 12, "estimate": 0},
                        "peek": {"visible": 16, "estimate": 5},
                    }[name][rule],
                )
