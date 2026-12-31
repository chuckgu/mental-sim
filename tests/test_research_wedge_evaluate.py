"""A held-out measurement has to use the same rules as development, on every site."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.research import wedge_evaluate as ev
from scripts.research.wedge_study import Job, Wedge


class FrozenBatch(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.dev = {"split": "development"}
        self.held = {"split": "evaluation"}
        self.job = Job("nominal", "demo-L4-L", "flat", Wedge(net=0))
        self.offset = replace(self.job, group="offset")
        self.training = dict(
            split="development",
            physics=ev.stamp(),
            controller=ev.controller_stamp(),
            passes=ev.wp.stamp(),
            sight=ev.sight.stamp(),
            dock=ev.dock.stamp(),
            windows_sha256=ev.report.digest(self.dev),
            traces=[dict(key=self.job.key, results=dict.fromkeys(ev.report.MULTI, {}))],
        )
        self.training["trace_list_sha256"] = ev.report.digest(self.training["traces"])

    def test_refuse_changes_before_reading_a_new_pair(self):
        with patch.object(ev, "jobs", return_value=[self.job]):
            ev.check_design(self.training, self.dev)
            for key in (
                "physics",
                "controller",
                "passes",
                "sight",
                "dock",
                "windows_sha256",
                "trace_list_sha256",
                "split",
            ):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    ev.check_design(dict(self.training, **{key: "other"}), self.dev)
        with patch.object(ev, "jobs", return_value=[self.job, self.offset]):
            with self.assertRaises(ValueError):
                ev.check_design(self.training, self.dev)

    def test_missing_branch_cannot_be_hidden_by_recounting_the_archive(self):
        job = replace(self.job, mode="along", site="004-L4-R")
        results = dict.fromkeys(
            {"along"} | ev.targets(job) | set(ev.wp.variants(job)), {}
        )
        children = [dict(key=job.key, results=results, outer=dict(sight={}), sight={})]
        training = dict(
            self.training, traces=children, trace_list_sha256=ev.report.digest(children)
        )
        with patch.object(ev, "jobs", return_value=[job]):
            ev.check_design(training, self.dev)
            item = children[0].pop("outer")
            training["trace_list_sha256"] = ev.report.digest(children)
            with self.assertRaises(ValueError):
                ev.check_design(training, self.dev)
            children[0]["outer"] = item
            del results["passes"]
            training["trace_list_sha256"] = ev.report.digest(children)
            with self.assertRaises(ValueError):
                ev.check_design(training, self.dev)

    def test_only_paired_conditions_in_one_batch(self):
        # No CT, raw label, or result from the real held-out set is read.
        with (
            patch.object(ev, "jobs", return_value=[self.job, self.offset]),
            patch.object(ev, "prepare") as access,
            patch.object(ev, "run") as solve,
            patch.object(ev.wp, "run") as passes,
            patch.object(ev.dock, "run") as dock,
            patch.object(ev.report, "archive", return_value={"example": True}) as audit,
        ):
            ev.cut(self.held, self.root, 4)
            access.assert_called_once_with(self.held, self.root)
            solve.assert_called_once_with(
                self.held, self.root, ("nominal", "offset"), 4
            )
            passes.assert_called_once_with(self.held, self.root, 4)
            dock.assert_called_once_with(self.held, self.root, 4)
            audit.assert_called_once_with(self.held, self.root)
            self.assertEqual(
                (self.root / "wedge-evaluation.json").read_text(), '{"example":true}\n'
            )
            solve.reset_mock()
            self.assertRaises(ValueError, ev.cut, self.dev, self.root, 4)
            solve.assert_not_called()

    def test_never_add_development_probes_after_measurement(self):
        with (
            patch.object(
                ev,
                "jobs",
                return_value=[self.job, self.offset, replace(self.job, group="angle")],
            ),
            patch.object(ev, "prepare") as access,
        ):
            self.assertRaises(ValueError, ev.cut, self.held, self.root, 4)
            access.assert_not_called()
