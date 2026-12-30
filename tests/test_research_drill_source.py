"""Observe accepted cuts without feeding any temperature back into M1."""

from unittest import TestCase
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from drillbench.studio.drill_source import (
    drill,
    Crossing,
    Passage,
    WorkMeter,
    local_work,
    cut_tape,
)
from drillbench.studio.sweep import Sweep, Action


class Recorder(TestCase):
    def test_only_the_explicit_second_version_is_used(self):
        from drillbench.studio.lamina import PRESETS

        self.assertTrue(all(x.version == 1 for x in PRESETS.values()))
        for name, hz in (("fluted", 80000), ("diamond", 40000)):
            p = drill(name)
            self.assertEqual(p.version, 2)
            self.assertEqual(p.rpm, hz)
            self.assertEqual(p.passes, 8)
            self.assertEqual(p.lamina.net, 0)
        with self.assertRaises(ValueError):
            drill("mixed")

    def test_effort_includes_lever_and_feed_and_only_the_accepted_step(self):
        patch = SimpleNamespace(
            axis=np.array([0.0, 0.0, 1.0]),
            omega=20.0,
            dt=0.1,
            grid=SimpleNamespace(h=0.25),
        )
        c = SimpleNamespace(
            delta=np.array([[0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]),
            ft=np.array([1.0, 0.5]),
            traction=np.array([[1.0, 0.0, -1.0], [1.0, 0.0, -0.5]]),
        )
        energy = local_work(patch, np.array([0.0, 0.0, 0.1]), c)
        np.testing.assert_allclose(energy, [0.0021, 0.00205], rtol=1.0e-13)

    def test_measured_tip_work_and_voxel_mask_unchanged(self):
        # A short, matched dry trace with the original instrument.
        a, b = Sweep(), Sweep()
        meter = WorkMeter.attach(b)
        action = Action((0.0, 0.0, -1.0), a.case.rpm)
        total = 0.0
        for _ in range(12):
            left = a.step(action).sample
            right = b.step(action).sample
            np.testing.assert_array_equal(left.tip_mm, right.tip_mm)
            self.assertEqual(left.cut.heat_j, right.cut.heat_j)
            np.testing.assert_array_equal(a.grid.wear, b.grid.wear)
            if right.cut.removed_mm3:
                indices, take, heat = meter.cells(right.cut)
                self.assertAlmostEqual(heat.sum(), left.cut.heat_j, 14)
                self.assertAlmostEqual(
                    take.sum() * b.grid.h**3, left.cut.removed_mm3, 14
                )
                self.assertEqual(len(np.unique(indices)), len(take))
                self.assertTrue((heat >= 0).all())
                total += heat.sum()
        self.assertGreater(total, 0.0)

    def test_crossings_choose_earliest_column_and_one_fraction_for_clock_and_heat(self):
        r = Passage((2, 1, 4), 1.0, (3.9, 3.8))
        r.add(
            0.02,
            np.array([3, 6, 7]),
            np.array([0.30, 0.12, 0.28]),
            np.array([0.1, 0.2, 0.3]),
        )
        r.add(0.03, np.array([], int), np.array([]), np.array([]))
        x = r.finish(np.ones((2, 1, 4), np.uint8), {"tool": "test"})
        self.assertEqual(len(x.stops), 2)
        self.assertAlmostEqual(x.stops[0].fraction, 0.25, 13)
        self.assertAlmostEqual(x.stops[1].fraction, 0.50, 13)
        self.assertAlmostEqual(x.stops[0].time_s, 0.005, 13)
        self.assertAlmostEqual(x.stops[1].heat_j, 0.3, 13)
        self.assertIsInstance(x.stops[0], Crossing)
        with TemporaryDirectory() as d:
            p = Path(d) / "work.npz"
            x.save(p)
            y = type(x).load(p)
            np.testing.assert_array_equal(x.cells, y.cells)
            self.assertEqual(y.stops, x.stops)
            self.assertEqual(y.summary, x.summary)

    def test_jump_and_invalid_increment_are_not_interpolated(self):
        r = Passage((1, 1, 2), 1.0, (1.75,))
        r.add(0.01, np.array([1]), np.array([0.5]), np.array([0.3]), broken=True)
        self.assertTrue(r.stops[0].jump)
        self.assertEqual(r.stops[0].fraction, 1.0)
        self.assertEqual(r.stops[0].actual_mm, 1.5)
        with self.assertRaises(ValueError):
            r.add(0.01, np.array([1]), np.array([0.8]), np.array([0.1]))

    def test_invalid_spacing_does_not_touch_the_arm(self):
        with self.assertRaises(ValueError):
            cut_tape("diamond", 4, 2)

    def test_export_recounts_volume_and_depth_from_voxels(self):
        from dataclasses import asdict, replace
        from scripts.research.drill_work import check
        from drillbench.studio.cut import SECOND

        path = Passage((1, 1, 18), 1 / 3)
        path.add(0.002, np.arange(18), np.ones(18), np.full(18, 0.5))
        info = dict(
            engine=SECOND[0],
            task=SECOND[1],
            experiment=asdict(drill("fluted")),
            burr="fluted",
            n=3,
            controller_ms=2,
            grid=[1, 1, 18],
            steps=1,
            duration_s=0.002,
            heat_j=9.0,
            rotation_j=10.0,
            feed_j=0.0,
            kinetic_j=0.0,
            fracture_j=1.0,
            removed_mm3=2 / 3,
            min_remaining_mm=0.0,
        )
        record = path.finish(np.full(path.shape, 2), info)
        case = ("fluted", 3, 2)
        self.assertEqual(check(record, case)["stream"], record.digest())
        for altered in (
            dict(steps=2),
            dict(removed_mm3=0.3),
            dict(engine="atlas-l4-m1/1"),
            dict(min_remaining_mm=0.2),
        ):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                check(replace(record, summary={**info, **altered}), case)
        with self.assertRaises(ValueError):
            check(replace(record, cells=np.zeros(18, dtype=np.int32)), case)
        wrong = replace(record.stops[0], fraction=0.5, time_s=0.001, heat_j=4.5)
        with self.assertRaises(ValueError):
            check(replace(record, stops=(wrong, *record.stops[1:])), case)


class OrdinaryDrive(TestCase):
    def test_replay_rejects_wrong_cell_even_when_every_step_total_matches(self):
        from dataclasses import replace
        from scripts.research.drill_work import compare_drive

        p = Passage((2, 1, 2), 1.0, ())
        for j in [1, 1, 0, 3]:
            p.add(0.002, np.array([j]), np.array([0.5]), np.array([1.0]))
        t = p.finish(np.ones(p.shape, dtype=np.uint8), {})

        def drive():
            wear = np.zeros(p.shape)
            for j, phase in enumerate(["layer", "sweep", "layer", "sweep"]):
                wear.flat[[1, 1, 0, 3][j]] += 0.5
                m = SimpleNamespace(dt_s=0.002, removed_mm3=0.5, heat_j=1.0)
                yield phase, 1 + j // 2, False, m, wear

        out = compare_drive(t, 1, drive())
        self.assertEqual(
            (out["first_pass"], out["endpoint"], out["opened"]), (2, 4, False)
        )
        for change in (
            dict(cells=np.array([3, 3, 0, 1], np.int32)),
            dict(heat=np.array([1.0, 0.75, 1.25, 1.0])),
            dict(dt=np.array([0.001, 0.003, 0.002, 0.002])),
        ):
            with self.assertRaises(ValueError):
                compare_drive(replace(t, **change), 1, drive())

    def test_perforation_and_dwell_define_distinct_endpoints(self):
        from scripts.research.drill_work import compare_drive

        p = Passage((1, 1, 2), 1.0, ())
        for k in range(5):
            p.add(0.002, np.array([], dtype=int), np.array([]), np.array([]))
        tape = p.finish(np.ones(p.shape, dtype=np.uint8), {})
        m = SimpleNamespace(dt_s=0.002, removed_mm3=0.0, heat_j=0.0)

        def drive(when):
            for j, phase in enumerate(["sweep", "layer", "sweep", "dwell", "stop"]):
                yield phase, 1 if j == 0 else 2, j >= when, m, np.zeros(p.shape)

        self.assertEqual(compare_drive(tape, 1, drive(1))["endpoint"], 2)
        self.assertEqual(compare_drive(tape, 1, drive(3))["endpoint"], 3)
        self.assertFalse(compare_drive(tape, 1, drive(3))["opened"])
        self.assertEqual(compare_drive(tape, 1, drive(3))["opening_phase"], "dwell")
        self.assertEqual(compare_drive(tape, 1, drive(3))["opening_s"], 0.008)
        self.assertIsNone(compare_drive(tape, 1, drive(5))["opening_s"])
        with self.assertRaises(ValueError):
            compare_drive(tape, 1, list(drive(1))[:-1])
        with self.assertRaises(ValueError):
            compare_drive(tape, 1, list(drive(1)) * 2)
