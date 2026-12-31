"""Checks for matched practice selection, exposure accounting and the held-out gate."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from . import features as f, study


def trials(n, *, success, harm, count=10):
    policy = study.label(n)
    rows = []
    for i in range(count):
        rules = {
            k: dict(applied=k == "touch" or i % 2 == 0, broken=i == 0)
            for k in study.RULES
        }
        rows.append(
            dict(
                policy=policy,
                case=f"p{i + 1:02d}.2",
                success=i < success,
                harm=success <= i < success + harm,
                time_s=10.0,
                directives=rules,
                verdict="timeout",
            )
        )
    return rows


class Study(unittest.TestCase):
    def test_tie_break_uses_harm_then_smaller_cohort(self):
        entries = {
            25: trials(25, success=5, harm=2),
            50: trials(50, success=4, harm=1),
            100: trials(100, success=4, harm=1),
        }
        summary = study.choose(entries)
        self.assertEqual(summary["selected"], 50)
        self.assertEqual(summary["practice"]["act-050"]["other"], 5)
        self.assertEqual(
            summary["practice"]["act-050"]["rules"]["dura"], dict(applied=5, broken=1)
        )
        entries[100] = trials(100, success=5, harm=1)
        self.assertEqual(study.choose(entries)["selected"], 100)

    def test_pair_only_cases_where_all_three_reached_the_instruction(self):
        entries = {n: trials(n, success=2, harm=1) for n in study.SIZES}
        entries[100][0]["directives"]["look"].update(applied=False, broken=False)
        entries[25][2]["directives"]["look"]["broken"] = True
        entries[25][4]["directives"]["look"]["broken"] = True
        entries[50][4]["directives"]["look"]["broken"] = True
        entries[100][4]["directives"]["look"]["broken"] = True
        entries[100][6]["directives"]["look"]["broken"] = True
        entries[50].reverse()  # Join on public case label, never row position.
        paired = study.paired(entries)
        self.assertEqual(
            paired["look"],
            {"common": 4, "broken_pattern": {"100": 1, "111": 1, "001": 1, "000": 1}},
        )
        self.assertEqual(paired["touch"]["common"], 10)
        for r in entries[50]:
            r["directives"]["look"].update(applied=False, broken=False)
        self.assertEqual(
            study.paired(entries)["look"], {"common": 0, "broken_pattern": {}}
        )

    def test_no_evaluation_rows_or_duplicates_in_selection(self):
        entries = {n: trials(n, success=3, harm=1) for n in study.SIZES}
        for bad in ("c01.2", "p03.2"):
            entries[25][0]["case"] = bad
            with self.assertRaisesRegex(ValueError, "practice"):
                study.choose(entries)
        entries[25] = trials(25, success=3, harm=1, count=9)
        with self.assertRaisesRegex(ValueError, "practice"):
            study.choose(entries)

    def test_selection_immutable_before_first_eval_command(self):
        with TemporaryDirectory() as root:
            target = Path(root)
            ticket = dict(selected=25, checkpoint="first")

            def run():
                self.assertEqual(
                    json.loads((target / "selection.json").read_text()), ticket
                )
                (target / "act-025.evaluation-2.json").write_text(
                    json.dumps({"task": f.TASK})
                )

            call = Mock(side_effect=run)
            study.once(target, ticket, call)
            study.once(target, ticket, call)
            call.assert_called_once()
            with self.assertRaises(ValueError):
                study.once(target, dict(ticket, selected=100), call)

    def test_completed_evaluation_cannot_be_relabelled_after_losing_the_selection(self):
        with TemporaryDirectory() as root:
            target = Path(root)
            table = target / "act-025.evaluation-2.json"
            study.once(
                target,
                dict(selected=25, checkpoint="first"),
                lambda: table.write_text("{}"),
            )
            (target / "selection.json").unlink()
            with self.assertRaisesRegex(ValueError, "selection"):
                study.once(target, dict(selected=25, checkpoint="second"), self.fail)

    def test_no_silent_retries_after_interrupted_submissions(self):
        with TemporaryDirectory() as root:
            failed = Mock(side_effect=RuntimeError("crash"))
            for error in ("crash", "started"):
                with self.assertRaisesRegex(RuntimeError, error):
                    study.once(Path(root), dict(selected=25), failed)
            failed.assert_called_once()

    def test_compare_requires_the_same_patient_definitions_as_the_table(self):
        ref = dict(task=f.TASK, plan={"a": 3}, cases={"c01.2": {"height": 1}})
        study.check_conditions(ref, dict(ref))
        for changes in (
            dict(task="l4-laminotomy/1"),
            dict(plan={}),
            dict(cases={"c01.2": {"height": 2}}),
        ):
            with self.assertRaisesRegex(ValueError, "reference"):
                study.check_conditions(ref, dict(ref, **changes))

    def test_report_binds_cases_and_directive_denominators(self):
        own = trials(100, success=2, harm=4, count=18)
        for i, row in enumerate(own):
            row["case"] = f"c{i + 1:02d}.2"
        both = study.comparison(own, 100)
        self.assertEqual(set(both), {"act-100", "force", "careful"})
        self.assertEqual(both["careful"]["success"], 18)
        self.assertEqual(both["force"]["harm"], 15)
        self.assertEqual(both["act-100"]["rules"]["touch"]["broken"], 1)
        with self.assertRaises(ValueError):
            study.comparison(own[:-1], 100)
