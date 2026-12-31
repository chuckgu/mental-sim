"""The suction study says where the tube was and measures what came back."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from drillbench.studio import bleed
from drillbench.studio.cannula import PORTAL
from drillbench.studio.sheath import from_lens
from drillbench.studio.wet import Experiment, irrigate
from scripts.research import inlet_study as study


def body(floor, field=(1.0, 0.8, 0.6, 0.9)):
    """Three tenths of cutting and then the wash, one value of the floor in each."""
    times = [0.1 * i for i in range(len(field) + len(floor))]
    bone = [0.0, 1.0, 2.0, 2.0] + [2.0] * len(floor)
    rows = [
        dict(
            time_s=t,
            removed_mm3=v,
            field=f,
            floor=seen,
            pressure_mmhg=15.0,
            flow_ml_min=[290.0, 100.0, 190.0],
        )
        for t, v, f, seen in zip(
            times, bone, [*field, *floor], [None] * len(field) + list(floor)
        )
    ]
    return dict(rows=rows, mineral_mm3=dict(released=2.0, aspirated=1.5))


class Measures(unittest.TestCase):
    def test_view_counts_while_bone_goes_and_the_floor_once_the_burr_is_out(self):
        m = study.measure(body([0.2, 0.7, 0.95, 0.99]))
        self.assertAlmostEqual(m["view_cutting"], 0.7)
        self.assertEqual((m["clear_after_s"], m["floor_end"]), (0.2, 0.99))
        self.assertEqual(m["aspirated"], 0.75)
        self.assertIsNone(study.measure(body([0.2, 0.7]))["clear_after_s"])

    def test_every_condition_enters_the_table_with_all_its_runs(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            for inlet in study.INLETS:
                for suction in study.SUCTION:
                    for k in (0, 1):
                        floor = [0.2, 0.95 if inlet == "lens" else 0.1 * k]
                        name = study.label(inlet, suction, k, 3)
                        text = json.dumps(body(floor))
                        (folder / f"{name}.json").write_text(text)
            table = study.collect(folder, shifts=(0, 1))
            self.assertEqual([len(row["runs"]) for row in table], [2] * 8)
            text = study.markdown(table)
            self.assertEqual(text.count("2회는 못 미침"), 4)
            self.assertEqual(text.count("|0.1±0.0|95.0±0.0|75±0|"), 4)
            with self.assertRaises(FileNotFoundError):
                study.collect(folder)


class Conditions(unittest.TestCase):
    def test_the_tube_is_where_the_condition_says(self):
        late = SimpleNamespace(time_s=9.0)
        shut = study.command("none")(late)
        self.assertFalse(shut.valve)
        for suction, mouth in (("portal", PORTAL), ("beside", study.BESIDE)):
            c = study.command(suction)(late)
            self.assertEqual((c.mouth_mm, c.valve), (mouth, True))
            self.assertEqual(c.vacuum_mmhg, study.VACUUM)
        self.assertLess(study.command("inside")(late).mouth_mm[2], 0.0)

    def test_the_recorded_cut_can_be_washed_from_the_endoscope(self):
        tape = irrigate(Experiment(width=0.0), capture=False)
        engines = [
            bleed.Entry(tape, jet=jet).bath.fluid.engine for jet in (None, from_lens())
        ]
        self.assertEqual(engines, ["atlas-l4-perfusion/1", "atlas-l4-perfusion/3"])


if __name__ == "__main__":
    unittest.main()
