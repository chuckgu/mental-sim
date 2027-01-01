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
    went = dict(aspirated=1.5, exited=0.3, deposited=0.15, suspended=0.05)
    return dict(rows=rows, mineral_mm3=dict(released=2.0, **went))


class Measures(unittest.TestCase):
    def test_view_counts_while_bone_goes_and_the_floor_once_the_burr_is_out(self):
        m = study.measure(body([0.2, 0.7, 0.95, 0.99]))
        self.assertAlmostEqual(m["view_cutting"], 0.7)
        self.assertEqual((m["clear_after_s"], m["floor_end"]), (0.2, 0.99))
        self.assertEqual((m["aspirated"], m["exited"]), (0.75, 0.15))
        self.assertAlmostEqual(m["left"], 0.10)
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
            self.assertEqual(text.count("|못 미침|"), 4)
            self.assertEqual(text.count("|0.1±0.0|95.0±0.0|75±0|15±0|10±0|"), 4)
            with self.assertRaises(FileNotFoundError):
                study.collect(folder)


class Published(unittest.TestCase):
    def test_the_document_shows_the_saved_runs(self):
        root = Path(study.__file__).parents[2]
        saved = json.loads((root / "benchmarks/inlet.json").read_text())
        rows = saved["conditions"]
        self.assertEqual([len(row["runs"]) for row in rows], [8] * 8)
        for row in rows:
            for r in row["runs"]:
                self.assertAlmostEqual(r["aspirated"] + r["exited"] + r["left"], 1.0, 6)
        text = (root / "docs/product/research/INLET.md").read_text()
        self.assertIn(study.markdown(rows), text)
        fine = json.loads((root / "benchmarks/inlet-fine.json").read_text())
        self.assertEqual((saved["cells_per_mm"], fine["cells_per_mm"]), (3, 6))
        self.assertEqual([len(r["runs"]) for r in fine["conditions"]], [1] * 8)
        self.assertIn(study.grids(rows, fine["conditions"]), text)

    def test_the_tube_places_keep_their_order_on_the_finer_grid(self):
        root = Path(study.__file__).parents[2] / "benchmarks"
        for name in ("inlet.json", "inlet-fine.json"):
            view = {
                (row["inlet"], row["suction"]): sum(
                    r["view_cutting"] for r in row["runs"]
                )
                for row in json.loads((root / name).read_text())["conditions"]
            }
            for inlet in study.INLETS:
                shut, portal, beside, inside = (view[inlet, s] for s in study.SUCTION)
                self.assertLess(shut, portal)
                self.assertLess(portal, beside)
                self.assertAlmostEqual(beside, inside, 6)
                self.assertLess(view["side", "beside"], view["lens", "portal"])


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
