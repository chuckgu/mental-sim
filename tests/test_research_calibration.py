"""Measurement ingestion, disjoint cohorts, bounded fitting and residuals."""

import json
from pathlib import Path
import tempfile
import unittest

from drillbench.studio.calibrate import parse, optimize, report, save, COLUMNS
from drillbench.studio.rig import Rig


def fixture(test="2.8"):
    return (
        ",".join(COLUMNS)
        + "\n"
        + "\n".join(
            [
                "synthetic,fit,a,005,rig_access,0,10,force_n,2,0.5",
                "synthetic,fit,a,005,rig_access,0,11,force_n,3,0.5",
                "synthetic,fit,a,005,rig_access,0,50,flow_au_s,6,0.25",
                f"synthetic,validation,b,034,rig_goal,100,10,force_n,{test},0.5",
                "synthetic,validation,b,034,rig_goal,100,50,flow_au_s,7,0.25",
            ]
        )
        + "\n"
    )


class Calibration(unittest.TestCase):
    def test_refuse_invalid_measurements_and_leakage(self):
        text = fixture()
        for a, b in [
            ("b,034", "b,005"),
            ("b,034", "a,034"),
            ("0.25", "0"),
            ("2.8", "-1"),
            ("2.8", "nan"),
            ("2.8", "inf"),
            ("2.8", "1e9999"),
            ("0,11", "0,10"),
            ("10,force", "110,force"),
            ("rig_access", "free"),
            ("flow_au_s", "blood_ml"),
            ("sample", ""),
            ("a,005", "../tmp,005"),
            ("synthetic,fit", "phantom,fit"),
        ]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                parse(
                    text.replace(a, b)
                    if a != "sample"
                    else text.split("synthetic,validation")[0]
                )
        self.assertEqual(len(parse(text)), 5)

    def test_only_fit_values_set_parameters_and_flow_is_profiled(self):
        rows = parse(fixture())
        predictions = {
            (1.0, 1.0): [1.0, 2.0, 4.0],
            (1.2, 1.0): [2.0, 3.0, 4.0],
            (1.2, 1.2): [2.0, 3.0, 4.0],
        }
        fit = optimize(rows, predictions, Rig())
        self.assertEqual(
            fit["parameters"], dict(resistance=1.2, stiffness=1.0, flow=1.5)
        )
        self.assertIn("stiffness", fit["ambiguous"])
        changed = optimize(parse(fixture("56")), predictions, Rig())
        self.assertEqual(changed, fit)
        saturated = optimize(
            parse(fixture().replace("6,0.25", "18,0.25")), predictions, Rig()
        )
        self.assertEqual(saturated["parameters"]["flow"], 1.8)
        self.assertIn("flow", saturated["at_limit"])

    def test_insensitive_parameter_is_never_labeled_as_measured(self):
        rows = parse(fixture())
        fit = optimize(
            rows, {(1.0, 1.0): [2.0, 3.0, 0.0], (1.2, 1.0): [2.0, 3.0, 0.0]}, Rig()
        )
        self.assertIn("flow", fit["ambiguous"])
        self.assertEqual(fit["parameters"]["flow"], 1.0)

    def test_engine_evaluation_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = fixture()
            result = report(
                raw, workspace=root, base=Rig(), grid=[(1.0, 1.0)], workers=1
            )
            self.assertEqual(result["card"]["counts"]["validation"]["cases"], 1)
            self.assertEqual(result["card"]["counts"]["fit"]["points"], 3)
            self.assertEqual(result["card"]["source"], "synthetic")
            self.assertEqual(len(result["residuals"]), 5)
            save(result, root / "out")
            self.assertEqual(
                Rig.from_json(
                    json.loads((root / "out/rig.json").read_text())
                ).stiffness,
                1,
            )
            self.assertTrue((root / "out/residuals.csv").is_file())
            self.assertTrue((root / "out/fit.json").is_file())
            with self.assertRaises(FileExistsError):
                save(result, root / "out")
            replay = report(
                raw.replace("rig_access", "recorded").replace("rig_goal", "recorded"),
                workspace=root,
                base=Rig(),
                grid=[(1.0, 1.0)],
                workers=1,
                commands=root / "out/commands",
            )
            self.assertEqual(result["card"]["metrics"], replay["card"]["metrics"])
