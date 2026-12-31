"""Version 2 changes the inlet, the cut and the powder. Version 1 stays as it was."""

from dataclasses import asdict
import json
import unittest

import numpy as np

from drillbench.studio import laminotomy as first
from drillbench.studio import laminotomy_two as two
from drillbench.studio.laminotomies import begin, recall
from drillbench.studio.cloud import MINERAL
from drillbench.studio.fragments import FragmentLaw
from drillbench.studio.cut import Layer, Mechanism
from drillbench.studio.lamina import RADIUS
from drillbench.studio.live import LiveRun, Machine, Motion
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.sheath import JetFlow
from scripts.research import laminotomy_outside as outside
from scripts.research import laminotomy_study as study


class Cases(unittest.TestCase):
    def test_each_case_repeats_one_of_version_1(self):
        old, new = dict(study.cases()), dict(study.cases(two.TASK))
        self.assertEqual([label + ".2" for label in old], list(new))
        for label, case in old.items():
            hidden = asdict(new[label + ".2"])
            self.assertEqual({k: hidden[k] for k in asdict(case)}, asdict(case))
        sizes = [c.powder for c in new.values()]
        self.assertEqual([sizes.count(x) for x in (0.5, 1.0, 2.0)], [6, 6, 6])

    def test_practice_uses_other_pieces_of_the_net(self):
        main = {c.net for _, c in study.cases(two.TASK)}
        mine = {c.net for _, c in outside.practice(two.TASK)}
        self.assertEqual((len(main), len(mine)), (18, 10))
        self.assertFalse(main & mine)

    def test_a_stored_case_comes_back_in_its_own_version(self):
        for case in (first.Case(below="dura", seed=4), two.Case(net=3, powder=2.0)):
            again = recall(json.loads(json.dumps(asdict(case))))
            self.assertIs(type(again), type(case))
            self.assertEqual(again, case)

    def test_values_outside_the_declared_uncertainty_are_refused(self):
        for bad in (
            dict(powder=0.4),
            dict(powder=2.1),
            dict(powder=float("nan")),
            dict(net=32),
            dict(net=1.0),
            dict(rise_mm=1.2),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                two.Case(**bad)


class Cut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = two.Case(net=5, powder=0.5)
        specimen = two.Laminotomy._specimen(cls.case)
        m = Machine(specimen, start_mm=(0.0, 0.0, RADIUS), rpm=80000.0)
        cls.part = m.run(400_000, Motion((0.0, 0.0, 0.0), 2.5, 80000.0)(m.world))

    def test_struts_belong_to_version_2_only(self):
        self.assertEqual(two.Laminotomy._specimen(self.case).version, 2)
        self.assertEqual(two.Laminotomy._specimen(self.case).lamina.net, 5)
        self.assertEqual(first.Laminotomy._specimen(first.Case()).version, 1)

    def test_finer_powder_keeps_its_mass_and_place(self):
        run = object.__new__(two._Run)
        run.powder = 1.0
        same = run._release(self.part)
        run.powder = 0.5
        half = run._release(self.part)
        plain = LiveRun._release(run, self.part)
        fine = (plain.phase == MINERAL) & np.isin(plain.diameter_mm, two.POWDER_MM)
        self.assertTrue(fine.any() and not fine.all())
        for a, b in ((same, 1.0), (half, 0.5)):
            for key in ("time_s", "position_mm", "velocity_mm_s", "volume_mm3"):
                np.testing.assert_array_equal(getattr(a, key), getattr(plain, key))
            np.testing.assert_array_equal(
                a.diameter_mm, np.where(fine, b, 1.0) * plain.diameter_mm
            )

    def test_the_sizes_are_those_of_rubbing(self):
        law, found = FragmentLaw(), set()
        for layer in Layer:
            for bite in (1.0, 5.0, 20.0, 80.0, 140.0, 300.0):
                bins = law.spectrum(layer, bite).bins
                found |= {
                    b.diameter_mm for b in bins if b.mode == Mechanism.ABRASION
                }
        self.assertEqual(found, set(two.POWDER_MM))


class Episode(unittest.TestCase):
    def test_only_the_hidden_side_of_an_episode_differs(self):
        scope, seen = None, []
        for case, flow in ((first.Case(), PressureFlow), (two.Case(), JetFlow)):
            env = begin(case, scope=scope)
            scope = env._eye.scope
            self.assertIs(type(env.entry.bath.fluid), flow)
            o = env.observe()
            seen.append((env.task, o.arm.shape, o.image.shape, o.tip_mm))
            o = env.step(first.Command(Motion(first.PLAN.start_mm, 0.0, 0.0)))
            self.assertAlmostEqual(o.time_s, 0.1)
            result = env.result(first.Report("handoff"))
            self.assertEqual(result["task"], env.task)
            self.assertEqual(result["verdict"], "unneeded_handoff")
        self.assertEqual([x[0] for x in seen], [first.TASK, two.TASK])
        self.assertEqual(seen[0][1:], seen[1][1:])


if __name__ == "__main__":
    unittest.main()
