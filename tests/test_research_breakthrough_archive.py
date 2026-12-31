"""Rebuild the published denominators and clocks without running a simulation."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import unittest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


class FirstOpening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((BENCH / "breakthrough-study.json").read_bytes())
        cls.rules = json.loads((BENCH / "breakthrough-rules.json").read_bytes())
        base = json.loads((BENCH / "breath.json").read_bytes())
        cls.previous = {
            i: dict(zip(base["columns"], row, strict=True))
            for i, row in enumerate(base["rows"][: base["groups"]["primary"]])
        }
        cls.rows = cls.data["rows"]
        cls.results = cls.data["aggregates"]

    def test_only_the_held_out_specimens_in_the_published_results(self):
        for name, field in (
            ("breath", "baseline_sha256"),
            ("breakthrough-rules", "rules_sha256"),
        ):
            digest = sha256((BENCH / f"{name}.json").read_bytes()).hexdigest()
            self.assertEqual(digest, self.data[field])
        hold = set(self.rules["evaluate"])
        self.assertEqual(hold, {"p01.2", "p03.2"})
        self.assertTrue(hold.isdisjoint(self.rules["develop"]))
        self.assertEqual(len(self.rows), 150)
        self.assertEqual(
            [r["trial"] for r in self.rows],
            [i for i, b in self.previous.items() if b["case"] in hold],
        )
        for r in self.rows:
            ref = self.previous[r["trial"]]
            self.assertEqual(
                (r["case"], r["phase"], r["k_n_mm"], r["excursion_mm"]),
                (ref["case"], ref["phase"], ref["k"], ref["size"]),
            )
            self.assertEqual(r["first_s"] is None, ref["first_s"] is None)
            if r["first_s"] is not None:
                self.assertAlmostEqual(r["first_s"], ref["first_s"], places=6)
                self.assertLessEqual(r["thin_s"], r["first_s"])

    def test_all_false_alarms_including_thin_walls_stay_in_the_cost(self):
        openings = sum(r["first_s"] is not None for r in self.rows)
        for name, s in self.results["signals"].items():
            early = thin = timely = 0
            sites = {region: 0 for region in s["by_region"]}
            alerts = []
            for r in self.rows:
                zero = round(r["first_s"] * 1e6) if r["first_s"] is not None else None
                item = r["alarms"][name]
                for sample, region, _, flag in item["false"]:
                    sites[region] += 1
                    t = (sample + 1) * 2000
                    self.assertTrue(zero is None or t < zero)
                    self.assertEqual(
                        flag, r["thin_s"] is not None and t >= round(r["thin_s"] * 1e6)
                    )
                    early += 1
                    thin += flag
                if item["post"]:
                    hit = item["post"]
                    i = hit["sample"]
                    self.assertEqual((i + 1) * 2000, zero + hit["alarm_us"])
                    self.assertGreaterEqual(hit["alarm_us"], 0)
                    self.assertEqual((i // 50 + 1) * 100000, zero + hit["action_us"])
                    alerts.append(hit["alarm_us"] / 1000)
                    at = (i // 50 + 1) * 100000
                    gap = r["first_dura_s"]
                    in_time = gap is None or at < round(gap * 1e6)
                    self.assertEqual(in_time, hit["before_contact"])
                    if (
                        not item["false"]
                        and in_time
                        and at - zero <= self.rules["timely_ms"] * 1000
                    ):
                        timely += 1
            self.assertEqual((sites, timely), (s["by_region"], s["first_timely"]))
            self.assertEqual(
                (early, thin, openings - len(alerts)),
                (s["false"], s["thin_false"], s["missed"]),
            )
            self.assertAlmostEqual(early * 1.3, s["extra_s"])
            self.assertEqual(median(alerts) if alerts else None, s["alarm_ms"])

    def test_an_early_stop_does_not_count_as_an_open_plate(self):
        for k in ("layer", "arm", "marker", "instant"):
            motions = []
            for r in self.rows:
                m = r["responses"][k]
                if m is None:
                    self.assertEqual(k, "instant")
                    self.assertIsNone(r["first_s"])
                    continue
                motions.append(m)
                self.assertEqual(m["contact"], m["peak_mm"] >= 0.6)
                self.assertEqual(m["opened"], m["opened_mm2"] > 0)
                if k in r["branches"]:
                    b = r["branches"][k]
                    self.assertEqual((b["sample"] // 50 + 1) / 10, m["action_s"])
                    self.assertAlmostEqual(
                        max(b["pre_peak_mm"], b["peak_mm"]), m["peak_mm"]
                    )
                    self.assertEqual(b["pre_mm2"], m["opened_mm2"])
                if k == "layer":
                    a = self.previous[r["trial"]]
                    self.assertEqual(
                        m["contact"],
                        max(a["deepest_mm"], a["lift.peak_mm"] or -10) >= 0.6,
                    )
            result = self.results["responses"][k]
            self.assertEqual(result["n"], len(motions))
            self.assertEqual(sum(m["contact"] for m in motions), result["contact"])
            self.assertEqual(
                sum(m["opened"] and not m["contact"] for m in motions),
                result["open_clear"],
            )

    def test_contacts_avoided_by_stopping_before_a_hole_are_reported_separately(self):
        opened = {r["trial"] for r in self.rows if r["first_s"] is not None}
        for name in ("arm", "marker"):
            pairs = self.results["paired_openings"][name]
            group = self.results["responses"][name]
            x = group["vs_layer"]
            reached = {
                r["trial"] for r in self.rows if r["responses"]["layer"]["contact"]
            }
            new = {r["trial"] for r in self.rows if r["responses"][name]["contact"]}
            holes = {r["trial"] for r in self.rows if r["responses"][name]["opened"]}
            self.assertEqual(pairs["n"], len(opened))
            self.assertEqual(pairs["contact"], len(new & opened))
            self.assertEqual(pairs["open_clear"], len(opened & (holes - new)))
            self.assertEqual(x["averted_open"], len((reached - new) & holes))
            self.assertEqual(x["averted_aborted"], len(reached - new - holes))
            self.assertEqual(x["closed_early"], len(opened - holes))
            self.assertEqual(x["new_contact"], len(new - reached))

    def test_first_withdrawal_cost_does_not_double_count_fallback(self):
        for method in ("arm", "marker"):
            alarmed = set()
            fallback = set()
            for row in self.rows:
                name = method + ".joint"
                alarm = row["alarms"][name]
                if alarm["false"]:
                    alarmed.add(row["trial"])
                elif not alarm["post"] and row["alarms"]["layer"]["false"]:
                    fallback.add(row["trial"])
            recorded = {
                r["trial"] for r in self.rows if r["responses"][method]["premature"]
            }
            self.assertEqual(recorded, alarmed | fallback)
            self.assertEqual(
                len(recorded), self.results["responses"][method]["premature"]
            )
            self.assertTrue(alarmed.isdisjoint(fallback))
