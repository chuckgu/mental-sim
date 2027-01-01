"""Verify the published CPU comparison without fetching any medical images."""

from dataclasses import asdict
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from drillbench.studio.laminar_window import Envelope, metrics
from scripts.research import laminar_measure as measure
from scripts.research import wedge_report as wr
from scripts.research import wedge_dock as dock
from scripts.research import wedge_passes as wp
from scripts.research import wedge_sight as sight
from scripts.research import wedge_study as ws
from scripts.research.wedge_figure import draw, entry_map

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks"
SPLITS = ("development", "evaluation")


class WedgeRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuts = {
            split: json.loads((BENCH / f"wedge-{split}.json").read_text())
            for split in SPLITS
        }
        cls.surfaces = {
            split: json.loads((BENCH / f"laminar-{split}.json").read_text())
            for split in SPLITS
        }

    def test_evaluation_sites_have_one_complete_paired_design(self):
        dev = self.surfaces["development"]
        data = self.surfaces["evaluation"]
        result = self.cuts["evaluation"]
        a, b = ({r["case"] for r in t["scans"]} for t in (dev, data))
        self.assertEqual((len(a), len(b)), (8, 4))
        self.assertFalse(a & b)
        self.assertEqual(data, measure.archive("evaluation", data["scans"]))
        self.assertEqual(result["source"]["license"], data["source"]["license"])
        self.assertEqual(set(result["sensor_drift"]), {"passes"})
        angles = {(-0.5, -2), (-0.5, 2), (0.5, -2), (0.5, 2)}
        poses = angles | {(z, 0) for z in (-0.5, -0.25, 0, 0.25, 0.5)}
        for site in result["geometry"]["measured"]:
            rows = [r for r in result["traces"] if r["job"]["site"] == site]
            self.assertEqual(len(rows), 1 + 2 * len(poses))
            (plate,) = [r for r in rows if r["job"]["kind"] == "plate"]
            self.assertEqual(plate["job"]["group"], "nominal")
            self.assertEqual(plate["job"]["mode"], "flat")
            for mode in ("flat", "along"):
                records = [
                    r
                    for r in rows
                    if r["job"]["kind"] == "wedge" and r["job"]["mode"] == mode
                ]
                self.assertEqual(
                    {
                        (v["shift_mm"], v["pitch_deg"])
                        for v in (r["job"]["offset"] for r in records)
                    },
                    poses,
                )
                for r in records:
                    self.assertEqual(r["seed"], plate["seed"])
                    self.assertEqual(
                        r["job"]["sample"]["thickness"],
                        plate["job"]["sample"]["thickness"],
                    )
                    self.assertEqual(r["job"]["inverse_pitch"], 3)
                    self.assertEqual(
                        set(r["results"]),
                        {"flat", "plan", "mean", "alarm", "avoid"}
                        if mode == "flat"
                        else {
                            "along",
                            "anchor",
                            "inspect02",
                            "inspect10",
                            "passes",
                            "guard",
                        },
                    )

    def test_evaluation_window_measurements_from_the_local_patches(self):
        data = self.surfaces["evaluation"]
        u, v = np.mgrid[-38:39, -66:67] * 0.05
        for scan in data["scans"]:
            for row in scan["windows"]:
                self.assertNotIn("controls", row)
                self.assertNotIn("quadrature_delta", row)
                if row["status"] != "measured" or "patch" not in row:
                    continue
                self.assertGreater(row["entry_lateral_mm"], 0)
                self.assertLessEqual(row["entry_arch_fraction"], 0.5)
                sheet = Envelope(*Envelope.unpack(row["patch"]).at(u, v), 0.05)
                for rect in (False, True):
                    rec = row["rectangle"] if rect else row
                    if "nominal" not in rec:
                        continue
                    m = metrics(sheet, rectangle=rect)
                    for k, tol in (
                        ("range_mm", 0.00201),
                        ("median_mm", 0.00101),
                        ("inner_span_mm", 0.00101),
                        ("outer_deg", 0.05),
                        ("between_deg", 0.10),
                    ):
                        self.assertAlmostEqual(
                            m[k],
                            rec["nominal"][k],
                            delta=tol,
                            msg=f"{row['site']}, {k}",
                        )

    def test_archive_has_all_matched_placements_and_no_duplicates(self):
        self.assertEqual({d["physics"] for d in self.cuts.values()}, {ws.stamp()})
        self.assertEqual({d["passes"] for d in self.cuts.values()}, {wp.stamp()})
        self.assertEqual(
            {d["controller"] for d in self.cuts.values()}, {ws.controller_stamp()}
        )
        for split, cut in self.cuts.items():
            self.assertEqual(cut["split"], split)
            self.assertEqual(cut["format"], "laminar-cut/1")
            self.assertEqual(
                cut["source"]["license"],
                "https://creativecommons.org/licenses/by-sa/4.0/",
            )
            geo = self.surfaces[split]
            self.assertEqual(cut["windows_sha256"], wr.digest(geo))
            self.assertEqual(cut["trace_list_sha256"], wr.digest(cut["traces"]))
            sites = set(ws.sites(geo))
            self.assertEqual(set(cut["geometry"]["measured"]), sites)
            self.assertEqual(
                len(sites) + len(cut["geometry"]["excluded"]), 2 * len(geo["scans"])
            )
            expected = wr.design(geo)
            self.assertEqual(cut["geometry"]["excluded"], expected["excluded"])
            for key, values in expected["measured"].items():
                saved = cut["geometry"]["measured"][key]
                for name, x in values.items():
                    if isinstance(x, bool):
                        self.assertIs(saved[name], x)
                    else:
                        np.testing.assert_allclose(saved[name], x, atol=1e-9, rtol=0)
            jobs = ws.jobs(geo)
            self.assertEqual(len({r["key"] for r in cut["traces"]}), len(jobs))
            for entry, j in zip(cut["traces"], jobs, strict=True):
                self.assertEqual(entry["key"], j.key)
                self.assertEqual(entry["seed"], j.seed)
                args = asdict(j)
                sample = args.pop("sample")
                self.assertEqual({k: entry["job"][k] for k in args}, args)
                saved = entry["job"]["sample"]
                self.assertEqual(saved.keys(), sample.keys())
                # The last bit of a small least-squares solution depends on BLAS.
                for k, v in sample.items():
                    self.assertAlmostEqual(saved[k], v, places=9)
                self.assertEqual(
                    set(entry["results"]),
                    wr.MULTI
                    if j.mode == "flat"
                    else {j.mode} | ws.targets(j) | set(wp.variants(j)),
                )

    def test_per_cut_receipts_include_unopened_and_aborted_trajectories(self):
        for cut in self.cuts.values():
            for e in cut["traces"]:
                for name, r in e["results"].items():
                    self.assertRegex(r["trace"], r"^[0-9a-f]{64}$")
                    self.assertEqual(
                        r["monitor"],
                        name in ("alarm", "avoid", "anchor", "anchor55", "guard")
                        or name.startswith("passes"),
                    )
                    if name.startswith(("anchor", "inspect")):
                        self.assertEqual(
                            r["planned_final_mm"], 0.55 if name.endswith("55") else 0.45
                        )
                    if name.startswith("inspect"):
                        checks = r["checks"]
                        self.assertIsNone(r["alarm_s"])
                        self.assertTrue(all(not c["seen"] for c in checks[:-1]))
                        self.assertAlmostEqual(
                            r["total_s"],
                            r["elapsed_s"]
                            + sum(max(0.0, 5.4 - c["motion_s"]) for c in checks),
                        )
                        if name.endswith("_55"):
                            self.assertEqual(checks, e["results"][name[:-3]]["checks"])
                        if r["reason"] == "inspected":
                            self.assertIs(checks[-1]["seen"], True)
                            self.assertAlmostEqual(
                                r["reset_mm"], checks[-1]["margin_mm"] + 0.15
                            )
                    self.assertEqual("on_plane_mm" in r, e["job"]["kind"] == "curved")
                    self.assertEqual(r["first_s"] is not None, r["area_mm2"] > 0)
                    self.assertEqual(r["shaft_s"] is not None, r["reason"] == "stem")
                    for prefix in ("", "fixed_"):
                        target = r[prefix + "target_s"]
                        self.assertEqual(
                            target is not None,
                            r[prefix + "area_mm2"] + 1e-9 >= cut["goal_mm2"],
                        )
                        if target is not None:
                            self.assertLessEqual(r["first_s"], target)
                            self.assertLessEqual(target, r["elapsed_s"])
                        else:
                            self.assertEqual(r[prefix + "peak_mm"], r["end_peak_mm"])
                        self.assertLessEqual(r[prefix + "peak_mm"], r["end_peak_mm"])
                    if e["job"]["kind"] in {"curved", "wedge"}:
                        self.assertEqual(set(r["access"]), set(wr.STRUCTURES))
                        info = cut["geometry"]["measured"][e["job"]["site"]]
                        self.assertEqual(
                            r["near_boundary"],
                            wr.uncertainty(r["access"], info["half_spacing_mm"]),
                        )
                    else:
                        self.assertIsNone(r["access"])

    def test_height_cases_share_the_alarm_and_the_same_binary_views(self):
        for cut in self.cuts.values():
            entries = [r for r in cut["traces"] if "anchor" in r["results"]]
            self.assertEqual(len(entries), 9 * len(cut["geometry"]["measured"]))
            for entry in entries:
                outcomes = entry["results"]
                alarm = outcomes["anchor"]
                if alarm["reason"] == "no_signal":
                    self.assertIsNone(alarm["reset_mm"])
                    self.assertIsNone(alarm["alarm_s"])
                    self.assertEqual(alarm["trace"], outcomes["along"]["trace"])
                if alarm["reset_mm"] is not None:
                    self.assertLessEqual(alarm["reset_mm"], 1.0)
                    self.assertLessEqual(alarm["alarm_s"], alarm["packet_s"] + 1e-9)
                    self.assertLess(alarm["packet_s"] - alarm["alarm_s"], 0.1)
                if "anchor55" in outcomes:
                    self.assertEqual(cut["split"], "development")
                    for key in ("alarm_s", "packet_s", "reset_mm", "ignored_packets"):
                        self.assertEqual(alarm[key], outcomes["anchor55"][key])
                a, b = (outcomes[k] for k in ("inspect02", "inspect10"))
                self.assertLessEqual(len(a["checks"]), len(b["checks"]))
                for low, high in zip(a["checks"], b["checks"]):
                    for key in ("at_s", "margin_mm", "motion_s"):
                        self.assertEqual(low[key], high[key])
                    if high["seen"]:
                        self.assertTrue(low["seen"])
                if a["checks"] == b["checks"]:
                    self.assertEqual(a["trace"], b["trace"])
                for row in (a, b):
                    self.assertEqual(
                        [c["margin_mm"] for c in row["checks"]],
                        [0.45, 0.15, -0.15, -0.45, -0.75][: len(row["checks"])],
                    )
                    if row["reason"] == "not_seen":
                        self.assertEqual(len(row["checks"]), 5)
                        self.assertIsNone(row["reset_mm"])

    def test_same_direction_stops_recompute_from_axial_averages_alone(self):
        for split, cut in self.cuts.items():
            for entry, job in zip(
                cut["traces"], ws.jobs(self.surfaces[split]), strict=True
            ):
                variants = wp.rates(job)
                if not variants:
                    continue
                rows = entry["results"]
                a, b = rows["passes"], rows["guard"]
                wp.verify(b, 0.0, guard=True)
                for metric in ("alarm_s", "pass_ratio", "readings", "decision_peak_mm"):
                    self.assertEqual(a[metric], b[metric])
                self.assertEqual(
                    b["lift_early"],
                    a["pass_ratio"] is not None and a["pass_ratio"] < 0.45,
                )
                if not b["lift_early"]:
                    self.assertEqual(a, b)
                else:
                    self.assertIsNone(b["reset_mm"])
                    self.assertLessEqual(b["decision_peak_mm"], b["end_peak_mm"])
                longest = max((rows[k]["readings"] for k in variants), key=len)
                for k, drift in variants.items():
                    row = rows[k]
                    wp.verify(row, drift)
                    history = row["readings"]
                    self.assertEqual(history, longest[: len(history)])
                    self.assertEqual(
                        row["decision_peak_mm"] is None, row["alarm_s"] is None
                    )
                    for i, r in enumerate(history):
                        f = r["force_n"] + drift * r["mean_s"]
                        if i < 2:
                            continue
                        old = history[i - 2]
                        ref = old["force_n"] + drift * old["mean_s"]
                        stop = i == len(history) - 1 and row["alarm_s"] is not None
                        self.assertEqual(stop, bool(ref != 0 and f < 0.90 * ref))
                        if stop:
                            self.assertAlmostEqual(row["pass_ratio"], f / ref)
                            self.assertEqual(row["alarm_s"], r["end_s"])
                            depth = max(0.02, min(0.32, 0.13 + 0.60 * (0.79 - f / ref)))
                            self.assertAlmostEqual(
                                row["reset_mm"], 1.35 - 0.30 * i + depth
                            )
                            self.assertLessEqual(
                                row["decision_peak_mm"], row["end_peak_mm"]
                            )
            self.assertEqual(
                set(cut["sensor_drift"]),
                {"passes", "passes_m30", "passes_p30", "passes_m10", "passes_p10"}
                if split == "development"
                else {"passes"},
            )
            for d in cut["sensor_drift"].values():
                self.assertEqual(d["signals"], d["on_pass"] + d["late"] + d["early"])
                self.assertEqual(d["n"], len(cut["geometry"]["measured"]))

    def test_all_counts_and_last_passing_error_are_reproducible(self):
        for cut in self.cuts.values():
            rows = cut["traces"]
            self.assertEqual(cut["nominal"], wr.paired(rows))
            self.assertEqual(cut["offsets"], wr.sensitivity(rows))
            self.assertEqual(cut["by_placement"], wr.sensitivity(rows, signed=True))
            self.assertEqual(cut["sensor_drift"], wr.drifts(rows))
            self.assertEqual(cut["withdrawal"], wr.withdrawal(rows))
            self.assertEqual(
                cut["withdrawal"]["n"], 9 * len(cut["geometry"]["measured"])
            )
            self.assertEqual(cut["all_cases"], wr.robustness(cut["offsets"]))
            self.assertEqual(cut["gaps_mm"], [0.1, 0.2, 0.3, 0.6, 1.0])
            self.assertEqual(cut["gap_mm"], 0.6)
            self.assertEqual(cut["goal_mm2"], 8)
            for kind in ("plate", "wedge"):
                for key, group in wr.table(rows, "nominal", kind).items():
                    d = cut["nominal"][kind][key]
                    peak = np.array([r["peak_mm"] for r in group])
                    measured = np.array([r["area_mm2"] for r in group]) + 1e-9 >= 8
                    self.assertEqual(d["joint"], int(sum(measured & (peak < 0.6))))
                    self.assertEqual(
                        d["gaps"], [int(sum(peak >= v)) for v in cut["gaps_mm"]]
                    )
                    self.assertEqual(
                        d["end_joint"],
                        sum(
                            r["area_mm2"] + 1e-9 >= 8 and r["end_peak_mm"] < 0.6
                            for r in group
                        ),
                    )
                    self.assertEqual(
                        d["median_total_s"],
                        float(
                            np.median([r.get("total_s", r["elapsed_s"]) for r in group])
                        ),
                    )
                    self.assertLessEqual(d["finish"], d["end_joint"])
                    self.assertLessEqual(d["finish"], d["accessible"])
                    self.assertLessEqual(d["fixed_finish"], d["fixed_joint"])
                    self.assertLessEqual(d["accessible"], d["joint"])

    def test_lens_table_from_the_first_opening_of_each_nominal_groove(self):
        for split, d in self.cuts.items():
            views = []
            self.assertEqual(d["sight"], sight.stamp())
            for item in d["traces"]:
                take = item["job"]["group"] == "nominal" and "passes" in item["results"]
                self.assertEqual(take, item["sight"] is not None)
                if not take:
                    continue
                v = item["sight"]
                views.append(v)
                r = item["results"]["passes"]
                self.assertLessEqual(v["time_s"], r["elapsed_s"] + 1.0e-8)
                self.assertLessEqual(v["open_mm2"], r["area_mm2"] + 1.0e-8)
                self.assertRegex(v["grid"], r"^[0-9a-f]{64}$")
                self.assertEqual(
                    set(v["seen"]),
                    {
                        s + str(a)
                        for s in ("-x", "+x", "-y", "+y")
                        for a in range(0, 41, 5)
                    },
                )
                for k, x in v["seen"].items():
                    self.assertGreaterEqual(x, 0)
                    self.assertLessEqual(x, v["open_mm2"])
                    for code in ("extra_mm", "extra_mm3"):
                        self.assertGreaterEqual(v[code][k], 0.0)
                    if x == v["open_mm2"]:
                        self.assertEqual(v["extra_mm3"][k], 0.0)
            self.assertEqual(len(views), len(d["geometry"]["measured"]))
            self.assertEqual(sight.summary(views), d["visibility"])
            for k, counts in d["visibility"]["counts"].items():
                self.assertEqual(
                    counts,
                    [
                        sum(v["seen"][k] + 1.0e-9 >= a for v in views)
                        for a in (0.20, 1.0)
                    ],
                )

    def test_outer_normal_images_are_paired_by_site_and_keep_the_original_exit(self):
        for split, d in self.cuts.items():
            self.assertEqual(d["dock"], dock.stamp())
            views = []
            for j, row in zip(ws.jobs(self.surfaces[split]), d["traces"], strict=True):
                self.assertEqual(row["outer"] is not None, dock.eligible(j))
                if not dock.eligible(j):
                    continue
                view = row["outer"]
                self.assertRegex(view["trace"], r"^[0-9a-f]{64}$")
                self.assertEqual(
                    view["sight"]["seen"].keys(), row["sight"]["seen"].keys()
                )
                geom = dock.geometry(j.sample)
                for key, v in geom.items():
                    if key == "sample":
                        self.assertEqual(v.keys(), view[key].keys())
                        for label, n in v.items():
                            self.assertAlmostEqual(n, view[key][label], places=9)
                    else:
                        np.testing.assert_allclose(view[key], v, atol=1.0e-9, rtol=0)
                w, _ = dock.rotate(j.sample)
                proj = j.sample.normals[1, 2] / w.normals[1, 2]
                self.assertGreaterEqual(view["original_mm2"], 0)
                self.assertLessEqual(
                    view["original_mm2"], view["sight"]["open_mm2"] * proj + 1.0e-9
                )
                views.append(view["sight"])
            self.assertEqual(len(views), d["visibility"]["n"])
            self.assertEqual(d["outer_visibility"], sight.summary(views))

    def test_chart_and_numeric_values_have_one_source(self):
        text = (REPO / "docs/product/research/WEDGE.svg").read_text()
        self.assertEqual(draw(self.cuts["development"]["traces"]), text)
        self.assertTrue(ET.fromstring(text).tag.endswith("svg"))
        layout = (REPO / "docs/product/research/WEDGE-ENTRY.svg").read_text()
        self.assertEqual(entry_map(self.cuts["development"]["traces"]), layout)
        root = ET.fromstring(layout)
        n = len(self.cuts["development"]["geometry"]["measured"])
        self.assertEqual(len(root.findall(".//{*}circle")), 2 * n)

    def test_withdrawal_plot_preserves_each_signal_and_its_paired_outcome(self):
        from scripts.research.wedge_figure import withdrawal_plot

        page = (REPO / "docs/product/research/WEDGE-FORCE.svg").read_text()
        self.assertEqual(page, withdrawal_plot(*(self.cuts[k] for k in SPLITS)))
        root = ET.fromstring(page)
        for split, cut in self.cuts.items():
            marks = root.findall(f".//{{*}}circle[@data-split='{split}']")
            rows = [
                r["results"]["passes"]
                for r in cut["traces"]
                if "passes" in r["results"]
            ]
            self.assertEqual(len(marks), len(rows))
            self.assertEqual(
                sum(t.get("data-lift") == "1" for t in marks),
                cut["withdrawal"]["withdrew"],
            )
            actual = sorted(
                (t.get("data-ratio"), t.get("data-peak"), t.get("data-limit"))
                for t in marks
            )
            expected = sorted(
                (
                    f"{r['pass_ratio']:.6f}",
                    f"{r['end_peak_mm']:.6f}",
                    str(int(r["end_peak_mm"] >= 0.6)),
                )
                for r in rows
            )
            self.assertEqual(actual, expected)

    def test_score_the_nine_placements_per_site_before_the_sign_test(self):
        from collections import Counter, defaultdict
        from math import comb

        wins = defaultdict(Counter)
        for entry in self.cuts["evaluation"]["traces"]:
            row = entry["results"]
            if "passes" not in row:
                continue
            counts = wins[entry["job"]["site"]]
            counts["attempts"] += 1
            for key in ("passes", "inspect10", "along", "anchor"):
                score = row[key]
                counts[key] += int(
                    score["area_mm2"] + 1e-9 >= 8 and score["end_peak_mm"] < 0.6
                )
        self.assertEqual(len(wins), 8)
        self.assertEqual({r["attempts"] for r in wins.values()}, {9})
        self.assertEqual(sum(r["passes"] for r in wins.values()), 55)
        for key, expected in (
            ("inspect10", (7, 1, 0, 0.015625)),
            ("along", (8, 0, 0, 0.0078125)),
            ("anchor", (7, 0, 1, 0.0703125)),
        ):
            delta = [r["passes"] - r[key] for r in wins.values()]
            better, worse = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
            n = better + worse
            # Two-sided exact sign test, conditional on the non-ties.
            p = min(
                1.0, 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2**n
            )
            self.assertEqual((better, delta.count(0), worse, p), expected)
