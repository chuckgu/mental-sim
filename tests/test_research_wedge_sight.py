"""Optical controls observe the first opening, never a later enlarged cut."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from drillbench.studio.lamina import TOP
from drillbench.studio.wedge import Wedge
from scripts.research import wedge_sight as ws


def grid(width=13):
    axes = (
        np.arange(width, dtype=float) - width // 2,
        np.arange(width, dtype=float) - width // 2,
        np.arange(-12.0, 3.0),
    )
    data = np.zeros(tuple(len(a) for a in axes), np.float32)
    initial = np.ones(data.shape[:2])
    kept = initial.copy()
    kept[width // 2, width // 2] = 0.0
    return SimpleNamespace(
        axes=tuple(a + t for a, t in zip(axes, TOP)),
        h=1.0,
        field=data,
        initial_mm=initial,
        remaining_mm=kept,
    )


class FirstStock(TestCase):
    def test_freeze_first_open_traverse_not_last(self):
        g = grid()
        c = ws.Capture()
        open_cell = np.s_[6, 6]
        g.remaining_mm[open_cell] = 0.2
        c.record(g, 0.45, 11.2)
        g.remaining_mm[open_cell] = 0.0
        g.field[6, 8, 10] = 1.0
        c.record(g, 0.15, 13.0)
        g.remaining_mm[7, 7] = 0.0
        g.field[6, 8, 10] = 0.0
        c.record(g, -0.15, 15.0)
        with TemporaryDirectory() as d:
            f = Path(d) / "grid.npz"
            code = c.save(f)
            snap = ws.load(f, code)
            self.assertEqual(snap.time_s, 13.0)
            self.assertTrue(snap.solid[6, 8, 10])
            self.assertEqual(snap.opened.sum(), 1)
            self.assertRaises(ValueError, ws.load, f, "bad")

    def test_verify_view_against_the_actual_pass_position_record(self):
        g = grid()
        snap = ws.Frame.read(g, 0.15, 2.0)
        record = {
            "readings": [{"end_s": 1.0}, {"end_s": 2.0}, {"end_s": 3.0}],
            "first_s": 1.9,
        }
        trace = np.zeros((3, 6))
        trace[:, 3] = [1.0, 2.0, 3.0]
        trace[:, 4] = [0.0, 1.0, 8.0]
        ws.verify(snap, record, trace)
        # A late picture of the wide slot cannot replace the first opening.
        with self.assertRaises(ValueError):
            ws.verify(ws.Frame.read(g, -0.15, 3.0), record, trace)
        with self.assertRaises(ValueError):
            ws.verify(snap, dict(record, first_s=0.5), trace)

    def test_no_opening_has_zero_view_not_a_missing_case(self):
        g = grid()
        g.remaining_mm[:] = 1.0
        g.initial_mm[1, 1] = 0.0
        g.remaining_mm[1, 1] = 0.0
        view = ws.measure(ws.Frame.read(g, 0.0, 10.0), Wedge())
        self.assertEqual(view["open_mm2"], 0)
        self.assertEqual(set(view["seen"].values()), {0.0})

    def test_ray_to_a_coaxial_lens_and_fractional_obstruction(self):
        g = grid()
        g.field[6, 6, 9] = 0.5
        r = ws.measure(ws.Frame.read(g, 0.15, 2.0), Wedge())
        self.assertAlmostEqual(r["seen"]["+y0"], 1.0)
        g.field[6, 6, 9] = 0.5001
        r = ws.measure(ws.Frame.read(g, 0.15, 2.0), Wedge())
        self.assertEqual(r["seen"]["+y0"], 0)
        # The 0.08 mm samples cross the same obstructing cell many times.
        self.assertEqual(r["extra_mm3"]["+y0"], 1.0)

    def test_one_wall_hides_only_one_end(self):
        g = grid()
        g.field[6, 7:, :12] = 1.0
        r = ws.measure(ws.Frame.read(g, 0.15, 2.0), Wedge())
        self.assertEqual(r["seen"]["+y30"], 0)
        self.assertEqual(r["seen"]["-y30"], 1)
        self.assertEqual(r["seen"]["+x30"], 1)
        self.assertEqual(r["seen"]["+y0"], 1)

    def test_block_continues_beyond_both_an_empty_column_and_the_array(self):
        g = grid(3)
        r = ws.measure(ws.Frame.read(g, 0.0, 3.0), Wedge(thickness=10))
        self.assertEqual(r["seen"]["+y30"], 0)
        self.assertEqual(r["seen"]["+y0"], 1)
        self.assertGreater(r["extra_mm"]["+y30"], 0)
        g = grid()
        g.initial_mm[6, 7] = 0.0
        q = ws.measure(ws.Frame.read(g, 0.0, 3.0), Wedge(thickness=10))
        self.assertEqual(q["seen"]["+y30"], 0)
        self.assertEqual(q["seen"]["-y30"], 1.0)

    def test_directional_counts_and_independent_rounding_of_cell_cutoff(self):
        g = grid()
        view = ws.measure(ws.Frame.read(g, 0.15, 2.0), Wedge())
        alt = ws.measure(ws.Frame.read(g, 0.15, 2.0), Wedge())
        alt["seen"]["-y30"] = 0.20
        alt["seen"]["+y30"] = 0.19
        alt["extra_mm"].update({"-y30": 2.0, "+y30": 1.0})
        alt["extra_mm3"].update({"-y30": 3.0, "+y30": 4.0})
        a = ws.summary([view, alt])
        self.assertEqual(a["counts"]["-y30"], [2, 1])
        self.assertEqual(a["counts"]["+y30"], [1, 1])
        self.assertEqual(a["extra30"]["min_either"]["mm"], [0.5, 1.0])
        self.assertEqual(a["extra30"]["min_either"]["mm3"], [1.5, 3.0])
        self.assertEqual(a["extra30"]["-y"]["mm"], [1.0, 2.0])
        self.assertEqual(a["extra30"]["+y"]["mm3"], [2.0, 4.0])
