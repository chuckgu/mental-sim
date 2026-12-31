"""The heat of a policy comes from its own commands, and from nothing else."""

from dataclasses import asdict, replace
import json
import unittest

import numpy as np

from drillbench.studio import laminotomy_two as two
from drillbench.studio.cut import Layer
from drillbench.studio.drill_heat import Bath, Spec
from drillbench.studio.laminotomy import PLAN, Case
from drillbench.studio.live import Motion
from drillbench.studio.thermometry import PROPERTIES, Tissue
from scripts.research import laminotomy_heat as heat
from scripts.research.laminotomy_limits import Bare


def record(case, steps):
    """What the referee would write down for these arm commands."""
    bare = Bare(case)
    world = bare.machine.world
    rows = [dict(time_s=0.0)]
    for motion in steps:
        bare.step(motion)
        tip = world.drive.tip - heat.TOP
        rows.append(
            dict(
                time_s=bare.entry.bath.elapsed_us * 1.0e-6,
                tip_mm=tip.tolist(),
                removed_mm3=float(world.grid.total_mm3),
                command=dict(arm=asdict(motion)),
            )
        )
    # As it comes back from the file.
    body = dict(hidden=asdict(case), trace=rows)
    return json.loads(json.dumps(body)), world.grid.heat_j


class Again(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y = PLAN.line_mm[0]
        bottom = PLAN.radius_mm - 2.0  # 2 mm into the bone
        cls.pecks = [
            *[Motion((x, y, PLAN.radius_mm + 0.3), 5.0, 0.0)] * 3,
            *[Motion((x, y, bottom), 2.0, PLAN.rpm)] * 13,
            *[Motion((x, y, 4.0), 5.0, 0.0)] * 3,
        ]
        cls.found = [record(c, cls.pecks) for c in (Case(), two.Case(net=3))]

    def test_both_versions_give_the_recorded_cut_and_all_of_its_heat(self):
        for body, joules in self.found:
            tape, stirred, pitch = heat.cut(body)
            self.assertGreater(joules, 1.0)
            self.assertAlmostEqual(tape.heat.sum(), joules, delta=1.0e-9 * joules)
            self.assertAlmostEqual(tape.dt.sum(), 0.1 * len(self.pecks))
            cut = (1.0 - tape.left.min()) > 0.0
            self.assertTrue(cut and stirred.any() and not stirred.all())
            self.assertAlmostEqual(pitch, 1 / 3)

    def test_a_record_that_says_something_else_is_refused(self):
        body = json.loads(json.dumps(self.found[0][0]))
        body["trace"][-1]["removed_mm3"] += 1.0e-9
        with self.assertRaisesRegex(ArithmeticError, "commands"):
            heat.cut(body)

    def test_more_heat_in_the_bone_and_less_bone_warm_the_tissue(self):
        film = json.loads(heat.FILM.read_text())
        tape, stirred, pitch = heat.cut(self.found[0][0])
        args = tape, stirred, pitch
        cold, warm, hot = (
            heat.warm(*args, 0.6, "water", share, film)["peak_c"]
            for share in (0, 30, 100)
        )
        self.assertLessEqual(cold, 37.0)
        self.assertLessEqual(warm, hot)
        thin = tape.layers[:, :, -7:]  # 2.3 mm of bone, cut 2 mm deep
        deep = tape.layers.shape[2]
        cells = tape.cells // deep * 7 + tape.cells % deep - (deep - 7)
        self.assertGreaterEqual(cells.min(), 0)
        shallow = replace(tape, layers=thin.copy(), cells=cells)
        found = heat.warm(shallow, stirred, pitch, 0.6, "water", 30, film)
        self.assertGreater(found["peak_c"], warm + 1.0)


class Bed(unittest.TestCase):
    def test_the_gap_lies_below_the_bone_and_is_never_too_thick(self):
        layers = np.full((4, 5, 6), Layer.CORTEX, np.uint8)
        spec = Spec(bath=Bath(3000.0, 2.0, 150.0))
        for gap, cells in ((0.6, 1), (1.6, 4), (0.1, 1)):
            d, n = heat.bed(layers, 1 / 3, gap, "fat", spec)
            self.assertEqual((n, d.t.shape), (cells, (4, 5, 6 + cells)))
            fat, bone = PROPERTIES[Tissue.FAT], PROPERTIES[Tissue.CORTICAL]
            self.assertTrue((d.k[:, :, :n] == fat.conductivity * 1.0e-3).all())
            self.assertTrue((d.k[:, :, n:] == bone.conductivity * 1.0e-3).all())

    def test_the_table_lists_the_median_and_the_range(self):
        def row(policy, peak):
            keys = [f"{f}-{s}" for f in heat.FILLINGS for s in heat.SHARES]
            surface = {k: dict(peak_c=peak, above_43_s=0.0) for k in keys}
            return dict(policy=policy, below="dura", surface=surface)

        text = heat.markdown([row("force", x) for x in (40.0, 41.0, 45.0)])
        self.assertEqual(text.count("41.0 [40.0~45.0]"), 6)
        self.assertIn("|`force`|dura|3|", text)


if __name__ == "__main__":
    unittest.main()
