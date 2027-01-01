"""Keep both comparison sizes paired and gate all work on the first model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree
from unittest.mock import patch

from . import convert, features as f, records, study, validation
from .test_study import trials
from .test_validation import trace


def entrants():
    out = {}
    for n in study.SIZES:
        for past in (False, True):
            rows = trials(n, success=5, harm=1)
            for row in rows:
                row["policy"] = study.label(n, past)
            out[n, past] = rows
    return out


def verified(path, practice):
    key, prefix, count = (
        (records.PRACTICE, "p", 10) if practice else ("drillbench-train/1", "d", 100)
    )
    path.mkdir()
    labels = [f"{prefix}{i + 1:02d}.2" for i in range(count)]
    proof = dict(
        key=key,
        labels=labels,
        episodes=["digest-" + name for name in labels],
        task=f.TASK,
        policy="careful",
        verification=dict(
            episodes=count, state_max_error=0, action_max_error=0, rgb_max_error=0
        ),
    )
    (path / "verification.json").write_text(json.dumps(proof))
    return proof


def training(miss=False):
    ref = trace(51, 50)
    ok = validation.trial(ref, ref)
    late = validation.trial(ref, trace(51))
    log = {}
    for n in study.SIZES:
        for past in (False, True):
            rows = [ok] * 7 + [late if (past and n == 100) == miss else ok] * 3
            check = validation.metrics(rows)
            checks = [dict(check, step=i * validation.INTERVAL) for i in range(1, 5)]
            log[study.label(n, past)] = dict(
                checks=checks,
                episodes=n,
                history=past,
                steps=4 * validation.INTERVAL,
                best_step=validation.INTERVAL,
            )
    return log


def prepared(miss=False):
    logs = training(miss)
    pilot = logs[study.label(100, True)]
    short = {
        name: dict(log, steps=20_000, checks=log["checks"][:2])
        for name, log in logs.items()
    }
    return pilot, {} if miss else short


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.test = convert.practice_path(self.data)
        self.a = verified(self.data, False)
        self.b = verified(self.test, True)

    def test_plan_binds_data_draws_and_validation_rule_before_training(self):
        plan = study.plan(self.data, "cpu")
        self.assertEqual(plan["sizes"], [25, 50, 100])
        self.assertEqual(plan["history"], [False, True])
        self.assertEqual(plan["validation"]["every"], 10000)
        self.assertEqual(plan["validation"]["max"], 40000)
        self.assertEqual(plan["validation"]["short"], 20000)
        self.assertEqual(plan["validation"]["tolerance"], 0.05)
        self.assertEqual(plan["validation"]["first"], study.label(100, True))
        self.assertEqual(plan["validation"]["gate"], 8)
        for attr, value in (
            ("key", self.a["key"]),
            ("labels", self.b["labels"][::-1]),
            ("episodes", self.a["episodes"][:10]),
            ("policy", "force"),
            ("labels", ["c01.2"] + self.b["labels"][1:]),
        ):
            bad = dict(self.b, **{attr: value})
            (self.test / "verification.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                study.plan(self.data, "cpu")

    def test_select_best_across_all_six_and_pair_only_common_exposures(self):
        group = entrants()
        picked = study.select(group)
        self.assertEqual((picked["selected"], picked["history"]), (25, False))
        group[25, True][0]["directives"]["dura"]["broken"] = False
        group[100, False][2]["directives"]["dura"]["applied"] = False
        group[25, True][5].update(success=True, harm=False)
        group[100, False].reverse()
        picked = study.select(group)
        self.assertEqual((picked["selected"], picked["history"]), (25, True))
        self.assertEqual(picked["contrast"]["net_difference"], 2)
        self.assertEqual(
            picked["contrast"]["rules"]["dura"],
            {"common": 4, "broken_pattern": {"01": 1, "00": 3}},
        )
        self.assertEqual(picked["paired"]["100"]["dura"]["common"], 4)
        self.assertEqual(picked["paired"]["25"]["dura"]["broken_pattern"]["10"], 1)
        group.pop((50, False))
        with self.assertRaises(ValueError):
            study.select(group)

    def test_stop_before_any_simulator_if_only_seven_timely_reports(
        self,
    ):
        ready = study.audit(*prepared())
        self.assertTrue(ready["passed"])
        bad = prepared(miss=True)
        with (
            patch.object(study, "fit_all", return_value=bad),
            patch.object(study, "test_policy") as play,
            patch.object(study, "review") as review,
        ):
            target = self.root / "models"
            self.assertFalse(study.run(self.data, target, "cpu", "evaluation"))
            saved = json.loads((target / "validation.json").read_text())
            self.assertFalse(saved["passed"])
            self.assertEqual(saved["best"][study.label(100, True)]["matched"], 7)
            self.assertFalse((target / "selection.json").exists())
            self.assertFalse((target / "evaluation-started.json").exists())
            play.assert_not_called()
            review.assert_not_called()

    def test_compare_first_report_lead_with_observed_release_per_case(self):
        group = entrants()
        observed = study.audit(*prepared())
        table = observed["best"][study.label(100, True)]
        table["trials"][0] = dict(table["trials"][0], delta_s=-0.5, timely=True)
        table["trials"][1] = dict(table["trials"][1], delta_s=-2.1, timely=False)
        rows = group[100, True]
        rows[0]["directives"]["release"].update(value=4.9)
        rows[2]["directives"]["release"].update(broken=True, value=4.1)
        rows.reverse()
        joined = study.release_timing(rows, table)
        self.assertEqual(joined["within_early"], dict(cases=1, applied=1, broken=1))
        self.assertEqual(joined["too_early"], dict(cases=1, applied=0, broken=0))
        self.assertEqual(joined["on_time"], dict(cases=8, applied=4, broken=1))
        self.assertEqual(joined["trials"]["p01.2"]["observed_s"], 4.9)

    def test_learning_curve_includes_all_six_series_and_selected_steps(self):
        from . import curves

        curves.write(self.root, training())
        raw = json.loads((self.root / "curve.json").read_text())
        plots = ElementTree.parse(self.root / "curve.svg")
        for n, past in study.MODELS:
            label = study.label(n, past)
            self.assertEqual(len(raw[label]["checks"]), 4)
            self.assertEqual(raw[label]["best_step"], 10000)
            self.assertEqual(
                set(raw[label]["checks"][0]),
                {"step", "score", "motion_error", "matched"},
            )
            self.assertEqual(len(plots.findall(f".//*[@id='{label}']")), 1)
            self.assertEqual(len(plots.findall(f".//*[@id='{label}-selected']")), 1)
        self.assertEqual(set(raw), {study.label(*k) for k in study.MODELS})

    def test_reject_spliced_history_and_incomplete_or_skipped_checks(self):
        for edit in (
            {"history": False},
            {"best_step": 20000},
            {"steps": 50000},
            {"checks": []},
        ):
            pilot, log = prepared()
            log[study.label(100, True)].update(edit)
            with self.assertRaises(ValueError):
                study.audit(pilot, log)
        pilot, log = prepared()
        log.pop(study.label(50, True))
        with self.assertRaises(ValueError):
            study.audit(pilot, log)

    def test_all_six_share_practice_then_only_one_enters_a_stub_evaluation(self):
        folder = self.root / "models"
        folder.mkdir()
        study.fixed(folder / "protocol.json", study.plan(self.data, "cpu"))
        study.fixed(folder / "pilot.json", study.schedule(prepared()[0]))
        base = self.root / "baseline.json"
        fixture = trials(50, success=1, harm=0, count=1)[0]
        fixture["case"] = "stub"
        baseline = dict(
            cases={"stub": {}},
            task=f.TASK,
            plan={},
            profile={},
            episodes=[dict(fixture, policy=k) for k in ("careful", "force")],
        )
        base.write_text(json.dumps(baseline))
        group = entrants()
        group[50, True][5].update(success=True, harm=False)
        played = []

        def simulate(dst, n, device, practice, past):
            self.assertEqual(dst, folder)
            self.assertEqual(device, "cpu")
            actor = study.label(n, past)
            self.assertTrue(json.loads((dst / "validation.json").read_text())["passed"])
            played.append((actor, practice))
            if practice:
                self.assertFalse((dst / "selection.json").exists())
                table = dict(episodes=group[n, past])
                path = dst / f"{actor}.practice-2.json"
            else:
                self.assertEqual(actor, "act-history-050")
                self.assertTrue((dst / "evaluation-started.json").exists())
                choice = json.loads((dst / "selection.json").read_text())
                self.assertEqual(choice["selected"], 50)
                self.assertTrue(choice["history"])
                path = dst / f"{actor}.evaluation-2.json"
                table = dict(baseline, episodes=[dict(fixture, policy=actor)])
            path.write_text(json.dumps(table))

        with (
            patch.object(study, "BASELINE", base),
            patch.object(study, "fit_all", return_value=prepared()),
            patch.object(study, "test_policy", side_effect=simulate),
            patch.object(study, "fingerprint", return_value={}),
            patch.object(study, "review"),
        ):
            for stage in ("train", "practice", "evaluation", "evaluation"):
                self.assertTrue(study.run(self.data, folder, "cpu", stage))
        self.assertEqual(
            played,
            [(study.label(*m), True) for m in study.MODELS]
            + [("act-history-050", False)],
        )
        final = json.loads((folder / "comparison.json").read_text())
        self.assertEqual(len(final["release_timing"]), 6)
        self.assertEqual(
            set(final["evaluation"]), {"careful", "force", "act-history-050"}
        )

    def test_only_selected_memory_policy_can_open_evaluation_once(self):
        ticket = dict(selected=50, history=True)
        table = self.root / "act-history-050.evaluation-2.json"
        study.once(self.root, ticket, lambda: table.write_text("{}"))
        study.once(self.root, ticket, self.fail)
        with self.assertRaises(ValueError):
            study.once(self.root, dict(ticket, history=False), self.fail)
